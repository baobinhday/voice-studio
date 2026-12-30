// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Resumable Hugging Face Hub snapshot downloader, DownloadRegistry, and local cache scanner.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use futures_util::StreamExt;
use reqwest::header::RANGE;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::{AbortHandle, JoinSet};
use tracing::{info, warn};

use crate::config::Settings;
use crate::db::{Database, ModelRow, NewModel};
use crate::error::AppError;
use crate::events::EventBus;
use crate::hardware::HardwareProfile;
use crate::hf::catalog::{
    find_catalog_entry, hf_source_repo, repo_id_variants, resolve_catalog_allow_patterns,
};
use crate::hf::inspector::{
    CACHE_WEIGHT_EXTENSIONS, HFInspectResult, HFSibling, NON_WEIGHT_AUX_FILENAMES,
    build_security_report, classify_task, inspect_repo, is_auxiliary_audio_repo,
    is_supported_mlx_audio_config, is_supported_transformers_config, resolve_hf_endpoint,
    select_driver, sibling_fingerprint,
};
use crate::inference::{acquire_driver_worker, can_python_adapter_load_format};
use crate::model_voices::sync_model_preset_voices;
use crate::queue::PriorityJobQueue;
use crate::state::AppState;
use crate::workers::{
    DriverSpec, EnvProvisioner, NativeRuntimeNeeds, RuntimeProvisioner, detect_local_model_format,
    is_vieneu_v3_q8_dir, load_driver_registry, resolve_espeak_ng_dylib, resolve_moss_codec_dir,
    resolve_native_binary_for_driver, resolve_ort_dylib, resolve_sea_g2p_runtime,
};

/// Spec saved so a paused single-repo or bundle download can resume cleanly.
#[derive(Debug, Clone)]
pub enum ResumeSpec {
    Single {
        repo_id: String,
        driver_override: Option<String>,
        trust_remote_code_approved: bool,
        hf_token: Option<String>,
    },
    Bundle {
        bundle_id: String,
        bundle_name: String,
        plan: Vec<Value>,
        trust_remote_code_approved: bool,
        hf_token: Option<String>,
    },
}

struct ActiveDownload {
    token: u64,
    abort: Option<AbortHandle>,
    cancel_reason: Option<String>,
    job_id: Option<String>,
    snapshot: Value,
    resume_spec: ResumeSpec,
    hf_home: PathBuf,
}

struct PausedDownload {
    snapshot: Value,
    resume_spec: ResumeSpec,
    hf_home: PathBuf,
}

#[derive(Default)]
struct RegistryInner {
    seq: u64,
    active: HashMap<String, ActiveDownload>,
    paused: HashMap<String, PausedDownload>,
}

/// Thread-safe registry tracking active and paused Hugging Face downloads.
#[derive(Clone, Default)]
pub struct DownloadRegistry {
    inner: Arc<Mutex<RegistryInner>>,
}

impl DownloadRegistry {
    pub async fn register_active(
        &self,
        repo_id: &str,
        initial_snapshot: Value,
        resume_spec: ResumeSpec,
        hf_home: PathBuf,
        job_id: Option<String>,
    ) -> u64 {
        let mut guard = self.inner.lock().await;
        guard.seq += 1;
        let token = guard.seq;
        guard.paused.remove(repo_id);
        guard.active.insert(
            repo_id.to_string(),
            ActiveDownload {
                token,
                abort: None,
                cancel_reason: None,
                job_id,
                snapshot: initial_snapshot,
                resume_spec,
                hf_home,
            },
        );
        token
    }

    pub async fn attach_job_id(&self, repo_id: &str, token: u64, job_id: String) {
        let mut guard = self.inner.lock().await;
        if let Some(entry) = guard.active.get_mut(repo_id)
            && entry.token == token
        {
            entry.job_id = Some(job_id);
        }
    }

    pub async fn attach_abort(&self, repo_id: &str, token: u64, abort: AbortHandle) {
        let mut guard = self.inner.lock().await;
        if let Some(entry) = guard.active.get_mut(repo_id)
            && entry.token == token
        {
            if entry.cancel_reason.is_some() {
                abort.abort();
            } else {
                entry.abort = Some(abort);
            }
        }
    }

    pub async fn update_snapshot(&self, repo_id: &str, snapshot: Value) {
        let mut guard = self.inner.lock().await;
        if let Some(entry) = guard.active.get_mut(repo_id)
            && entry.cancel_reason.is_none()
        {
            entry.snapshot = snapshot;
        }
    }

    pub async fn cancel_reason(&self, repo_id: &str) -> Option<String> {
        self.inner
            .lock()
            .await
            .active
            .get(repo_id)
            .and_then(|e| e.cancel_reason.clone())
    }

    pub async fn unregister_active(&self, repo_id: &str, token: u64) -> Option<String> {
        let mut guard = self.inner.lock().await;
        if guard.active.get(repo_id).is_some_and(|e| e.token == token) {
            return guard.active.remove(repo_id).and_then(|e| e.cancel_reason);
        }
        None
    }

    pub async fn list_downloads(&self) -> Vec<Value> {
        let guard = self.inner.lock().await;
        let mut out: Vec<Value> = guard.active.values().map(|e| e.snapshot.clone()).collect();
        out.extend(guard.paused.values().map(|e| e.snapshot.clone()));
        out
    }

    pub async fn get_resume_spec(&self, repo_id: &str) -> Option<ResumeSpec> {
        self.inner
            .lock()
            .await
            .paused
            .get(repo_id)
            .map(|p| p.resume_spec.clone())
    }

    pub async fn mark_resumed(&self, repo_id: &str) {
        self.inner.lock().await.paused.remove(repo_id);
    }

    /// Pause an active download while preserving `.incomplete` partial files.
    pub async fn pause(
        &self,
        repo_id: &str,
        event_bus: &EventBus,
        queue: &PriorityJobQueue,
    ) -> Option<Value> {
        let (abort, job_id, paused_snap) = {
            let mut guard = self.inner.lock().await;
            let Some(entry) = guard.active.get_mut(repo_id) else {
                return guard.paused.get(repo_id).map(|p| p.snapshot.clone());
            };
            entry.cancel_reason = Some("pause".to_string());
            let mut snap = entry.snapshot.clone();
            if let Some(obj) = snap.as_object_mut() {
                obj.insert("status".to_string(), json!("paused"));
                obj.insert("speed_bytes_per_sec".to_string(), json!(0.0));
            }
            let abort = entry.abort.take();
            let jid = entry.job_id.clone();
            let resume_spec = entry.resume_spec.clone();
            let hf_home = entry.hf_home.clone();
            guard.paused.insert(
                repo_id.to_string(),
                PausedDownload {
                    snapshot: snap.clone(),
                    resume_spec,
                    hf_home,
                },
            );
            (abort, jid, snap)
        };
        if let Some(h) = abort {
            h.abort();
        }
        if let Some(jid) = job_id {
            queue.cancel(&jid).await;
        }
        event_bus.publish("download.progress", paused_snap.clone());
        Some(paused_snap)
    }

    /// Cancel an active or paused download and clean up `.incomplete` partial files.
    pub async fn cancel(
        &self,
        repo_id: &str,
        hf_home: &Path,
        event_bus: &EventBus,
        queue: &PriorityJobQueue,
    ) -> Option<Value> {
        let (found, abort, job_id, target_home, snap_meta) = {
            let mut guard = self.inner.lock().await;
            let mut found = false;
            let mut abort = None;
            let mut job_id = None;
            let mut target_home = hf_home.to_path_buf();
            let mut snap_meta = json!({});
            if let Some(entry) = guard.active.get_mut(repo_id) {
                found = true;
                entry.cancel_reason = Some("cancel".to_string());
                abort = entry.abort.take();
                job_id = entry.job_id.clone();
                target_home = entry.hf_home.clone();
                snap_meta = entry.snapshot.clone();
            }
            if let Some(paused) = guard.paused.remove(repo_id) {
                found = true;
                target_home = paused.hf_home;
                if snap_meta.as_object().is_none_or(|o| o.is_empty()) {
                    snap_meta = paused.snapshot;
                }
            }
            (found, abort, job_id, target_home, snap_meta)
        };
        if !found {
            return None;
        }
        if let Some(h) = abort {
            h.abort();
        }
        if let Some(jid) = job_id {
            queue.cancel(&jid).await;
        }
        let removed_files = cleanup_incomplete_hf_cache(&target_home, repo_id);
        let total_bytes = snap_meta
            .get("total_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cancelled_payload = json!({
            "repo_id": repo_id,
            "revision_sha": snap_meta.get("revision_sha"),
            "status": "cancelled",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": total_bytes,
            "speed_bytes_per_sec": 0.0,
        });
        event_bus.publish("download.progress", cancelled_payload);
        Some(json!({
            "repo_id": repo_id,
            "status": "cancelled",
            "removed_files": removed_files,
        }))
    }
}

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut sum = 0_u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            sum = sum.saturating_add(dir_size_bytes(&p));
        } else if let Ok(meta) = p.metadata() {
            sum = sum.saturating_add(meta.len());
        }
    }
    sum
}

/// Remove `.incomplete` partial blobs and empty orphaned repo dirs for `repo_id`.
#[must_use]
pub fn cleanup_incomplete_hf_cache(hf_home: &Path, repo_id: &str) -> usize {
    let repo_folder = format!("models--{}", repo_id.replace('/', "--"));
    let mut removed = 0_usize;
    for root in [hf_home.join(&repo_folder), hf_home.join("hub").join(&repo_folder)] {
        if !root.exists() {
            continue;
        }
        let mut stack = vec![root.clone()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.to_string_lossy().ends_with(".incomplete")
                    && fs::remove_file(&p).is_ok()
                {
                    removed += 1;
                }
            }
        }
        let snaps = root.join("snapshots");
        let has_snaps = snaps.is_dir()
            && fs::read_dir(&snaps).is_ok_and(|mut it| it.next().is_some());
        if !has_snaps {
            let _ = fs::remove_dir_all(&root);
        }
    }
    removed
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p_bytes = pattern.as_bytes();
    let t_bytes = text.as_bytes();
    let (mut pi, mut ti) = (0_usize, 0_usize);
    let mut star_idx: Option<usize> = None;
    let mut match_ti = 0_usize;
    while ti < t_bytes.len() {
        if pi < p_bytes.len() && (p_bytes[pi] == t_bytes[ti] || p_bytes[pi] == b'?') {
            pi += 1;
            ti += 1;
        } else if pi < p_bytes.len() && p_bytes[pi] == b'*' {
            star_idx = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p_bytes.len() && p_bytes[pi] == b'*' {
        pi += 1;
    }
    pi == p_bytes.len()
}

pub(crate) fn is_allowed_file(filename: &str, allow_patterns: &[&str]) -> bool {
    if allow_patterns.is_empty() {
        return true;
    }
    let lower = filename.to_ascii_lowercase();
    allow_patterns
        .iter()
        .any(|pat| wildcard_match(&pat.to_ascii_lowercase(), &lower))
}

fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    Ok(hex)
}

fn link_or_copy_file(src: &Path, dst: &Path) -> std::io::Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    if fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst)?;
    Ok(())
}

/// Build a map of allowed repository relative paths to their strongest HF fingerprint.
#[must_use]
pub fn build_file_hashes_map(
    siblings: &[HFSibling],
    allow_patterns: &[&str],
) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for sib in siblings {
        if sib.rfilename.starts_with('/')
            || sib.rfilename.split('/').any(|p| p == "..")
            || !is_allowed_file(&sib.rfilename, allow_patterns)
        {
            continue;
        }
        if let Some(fp) = sibling_fingerprint(sib) {
            map.insert(sib.rfilename.clone(), fp.to_string());
        }
    }
    map
}

fn parse_saved_file_hashes(metadata_json: &str) -> Option<HashMap<String, String>> {
    let val: Value = serde_json::from_str(metadata_json).ok()?;
    let obj = val.get("file_hashes")?.as_object()?;
    let mut out = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if let Some(s) = v.as_str() {
            out.insert(k.clone(), s.to_string());
        }
    }
    Some(out)
}

fn try_reuse_from_previous_snapshot(
    prev_dir: &Path,
    prev_hashes: Option<&HashMap<String, String>>,
    sib: &HFSibling,
    dst: &Path,
) -> bool {
    let prev_path = prev_dir.join(&sib.rfilename);
    let Ok(meta) = prev_path.metadata() else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    if sib.size > 0 && meta.len() != sib.size {
        return false;
    }
    let Some(expected_fp) = sibling_fingerprint(sib) else {
        return false;
    };
    let matches_saved = prev_hashes
        .and_then(|m| m.get(&sib.rfilename))
        .is_some_and(|saved| saved == expected_fp);
    let matches_lfs = if matches_saved {
        true
    } else if let Some(expected_sha) = sib.lfs_sha256.as_deref() {
        sha256_file_hex(&prev_path).is_ok_and(|actual| actual.eq_ignore_ascii_case(expected_sha))
    } else {
        false
    };
    if !matches_lfs {
        return false;
    }
    link_or_copy_file(&prev_path, dst).is_ok()
}

fn replace_file_atomically(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        #[cfg(target_os = "windows")]
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::AlreadyExists | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            let _ = fs::remove_file(dst);
            fs::rename(src, dst)
        }
        Err(err) => Err(err),
    }
}

fn emit_download_failed(
    event_bus: &EventBus,
    repo_id: &str,
    revision_sha: &str,
    error: &str,
    bundle_meta: Option<&Value>,
) {
    let mut payload = json!({
        "repo_id": repo_id,
        "revision_sha": revision_sha,
        "status": "failed",
        "progress": 0.0,
        "error": error,
    });
    if let (Some(obj), Some(Value::Object(meta))) = (payload.as_object_mut(), bundle_meta) {
        for (k, v) in meta {
            obj.insert(k.clone(), v.clone());
        }
    }
    event_bus.publish("download.progress", payload);
}

/// Download repository snapshot files into `<hf_home>/hub/models--<owner>--<repo>/snapshots/<sha>/`.
#[allow(clippy::too_many_arguments)]
pub async fn download_repo_snapshot(
    client: &reqwest::Client,
    endpoint: &str,
    inspect: &HFInspectResult,
    hf_home: &Path,
    hf_token: Option<&str>,
    allow_patterns: &[&str],
    downloads: &DownloadRegistry,
    event_bus: &EventBus,
    bundle_meta: Option<&Value>,
    previous_snapshot: Option<(&Path, Option<&HashMap<String, String>>)>,
) -> Result<(PathBuf, u64), AppError> {
    let base = resolve_hf_endpoint(Some(endpoint));
    let repo_folder = format!("models--{}", inspect.repo_id.replace('/', "--"));
    let repo_root = hf_home.join("hub").join(&repo_folder);
    let snap_dir = repo_root.join("snapshots").join(&inspect.revision_sha);
    let refs_dir = repo_root.join("refs");
    fs::create_dir_all(&snap_dir)?;
    fs::create_dir_all(&refs_dir)?;

    let files_to_fetch: Vec<_> = inspect
        .siblings
        .iter()
        .filter(|s| {
            !s.rfilename.starts_with('/')
                && !s.rfilename.split('/').any(|p| p == "..")
                && is_allowed_file(&s.rfilename, allow_patterns)
        })
        .cloned()
        .collect();
    if files_to_fetch.is_empty() {
        return Err(AppError::BadRequest(format!(
            "No downloadable files found in '{}'",
            inspect.repo_id
        )));
    }
    let files_total = files_to_fetch.len();
    let total_bytes: u64 = files_to_fetch.iter().map(|s| s.size).sum();
    let mut downloaded_total = 0_u64;
    let started = Instant::now();
    let mut last_emit = Instant::now();

    let emit_progress = |status: &str, dl: u64, done: usize, force: bool, now: Instant, last: Instant| {
        if !force && now.duration_since(last).as_millis() < 250 {
            return;
        }
        let elapsed = now.duration_since(started).as_secs_f64().max(0.05);
        let speed = (dl as f64 / elapsed).round();
        let ratio = if total_bytes > 0 {
            (dl as f64 / total_bytes as f64).clamp(0.0, 0.99)
        } else {
            ((done as f64) / (files_total.max(1) as f64)).clamp(0.0, 0.99)
        };
        let mut payload = json!({
            "repo_id": inspect.repo_id,
            "revision_sha": inspect.revision_sha,
            "status": status,
            "progress": (ratio * 10000.0).round() / 10000.0,
            "downloaded_bytes": dl,
            "total_bytes": total_bytes.max(dl),
            "speed_bytes_per_sec": speed,
            "files_done": done,
            "files_total": files_total,
        });
        if let Some(Value::Object(bm)) = bundle_meta
            && let Some(obj) = payload.as_object_mut()
        {
            for (k, v) in bm {
                obj.insert(k.clone(), v.clone());
            }
        }
        event_bus.publish("download.progress", payload);
    };

    emit_progress("downloading", 0, 0, true, Instant::now(), last_emit);

    for (idx, sib) in files_to_fetch.iter().enumerate() {
        if let Some(reason) = downloads.cancel_reason(&inspect.repo_id).await {
            return Err(AppError::ClientClosed(format!("Download {reason}")));
        }
        let target = snap_dir.join(&sib.rfilename);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        if target.is_file()
            && (sib.size == 0 || target.metadata().is_ok_and(|m| m.len() >= sib.size))
        {
            downloaded_total = downloaded_total.saturating_add(
                target.metadata().map(|m| m.len()).unwrap_or(sib.size),
            );
            emit_progress("downloading", downloaded_total, idx + 1, false, Instant::now(), last_emit);
            continue;
        }
        if let Some((prev_dir, prev_hashes)) = previous_snapshot
            && try_reuse_from_previous_snapshot(prev_dir, prev_hashes, sib, &target)
        {
            downloaded_total = downloaded_total.saturating_add(
                target.metadata().map(|m| m.len()).unwrap_or(sib.size),
            );
            emit_progress("downloading", downloaded_total, idx + 1, false, Instant::now(), last_emit);
            continue;
        }

        let incomplete = PathBuf::from(format!("{}.incomplete", target.display()));
        let url = format!(
            "{base}/{}/resolve/{}/{}",
            hf_source_repo(&inspect.repo_id),
            inspect.revision_sha,
            sib.rfilename
        );
        let build_req = |range_start: u64| {
            let mut r = client.get(&url);
            if let Some(tok) = hf_token.map(str::trim).filter(|s| !s.is_empty()) {
                r = r.bearer_auth(tok);
            }
            if range_start > 0 {
                r = r.header(RANGE, format!("bytes={range_start}-"));
            }
            r
        };

        const MAX_FILE_RETRIES_NO_PROGRESS: u32 = 5;
        const PROGRESS_RESET_BYTES: u64 = 1024 * 1024;
        let file_base_downloaded = downloaded_total;
        let mut consecutive_failures = 0_u32;

        loop {
            if let Some(reason) = downloads.cancel_reason(&inspect.repo_id).await {
                return Err(AppError::ClientClosed(format!("Download {reason}")));
            }
            let effective_existing_len = incomplete.metadata().map(|m| m.len()).unwrap_or(0);
            let resp = match build_req(effective_existing_len).send().await {
                Ok(r) => r,
                Err(e) => {
                    consecutive_failures += 1;
                    if consecutive_failures > MAX_FILE_RETRIES_NO_PROGRESS {
                        return Err(AppError::Internal(format!(
                            "Download failed for {}: {e}",
                            sib.rfilename
                        )));
                    }
                    let delay_secs = (1_u64 << consecutive_failures.min(4)).min(12);
                    warn!(
                        "Download request failed for {}/{} ({e}); retry {consecutive_failures}/{MAX_FILE_RETRIES_NO_PROGRESS} in {delay_secs}s",
                        inspect.repo_id, sib.rfilename
                    );
                    tokio::time::sleep(Duration::from_secs(delay_secs)).await;
                    continue;
                }
            };
            let status = resp.status();
            if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && effective_existing_len > 0 {
                if sib.size > 0 && effective_existing_len == sib.size {
                    downloaded_total = file_base_downloaded.saturating_add(effective_existing_len);
                    replace_file_atomically(&incomplete, &target)?;
                    break;
                }
                let _ = fs::remove_file(&incomplete);
                continue;
            }
            if matches!(
                status,
                reqwest::StatusCode::REQUEST_TIMEOUT | reqwest::StatusCode::TOO_MANY_REQUESTS
            ) || status.is_server_error()
            {
                consecutive_failures += 1;
                if consecutive_failures > MAX_FILE_RETRIES_NO_PROGRESS {
                    return Err(AppError::Internal(format!(
                        "Download HTTP {status} for {}/{}",
                        inspect.repo_id, sib.rfilename
                    )));
                }
                let delay_secs = (1_u64 << consecutive_failures.min(4)).min(12);
                warn!(
                    "Download HTTP {status} for {}/{}; retry {consecutive_failures}/{MAX_FILE_RETRIES_NO_PROGRESS} in {delay_secs}s",
                    inspect.repo_id, sib.rfilename
                );
                tokio::time::sleep(Duration::from_secs(delay_secs)).await;
                continue;
            }
            if !status.is_success() {
                return Err(AppError::Internal(format!(
                    "Download HTTP {status} for {}/{}",
                    inspect.repo_id, sib.rfilename
                )));
            }

            let (mut file, mut file_bytes) =
                if status == reqwest::StatusCode::PARTIAL_CONTENT && effective_existing_len > 0 {
                    (
                        fs::OpenOptions::new().append(true).open(&incomplete)?,
                        effective_existing_len,
                    )
                } else {
                    (File::create(&incomplete)?, 0_u64)
                };
            downloaded_total = file_base_downloaded.saturating_add(file_bytes);

            let mut bytes_this_attempt = 0_u64;
            let mut stream_err: Option<String> = None;
            let mut stream = resp.bytes_stream();
            while let Some(chunk_res) = stream.next().await {
                if let Some(reason) = downloads.cancel_reason(&inspect.repo_id).await {
                    return Err(AppError::ClientClosed(format!("Download {reason}")));
                }
                let chunk = match chunk_res {
                    Ok(c) => c,
                    Err(e) => {
                        stream_err = Some(format!("Stream error for {}: {e}", sib.rfilename));
                        break;
                    }
                };
                file.write_all(&chunk)?;
                let len = chunk.len() as u64;
                file_bytes = file_bytes.saturating_add(len);
                bytes_this_attempt = bytes_this_attempt.saturating_add(len);
                downloaded_total = file_base_downloaded.saturating_add(file_bytes);
                let now = Instant::now();
                if now.duration_since(last_emit).as_millis() >= 250 {
                    let snap_val = json!({
                        "repo_id": inspect.repo_id,
                        "revision_sha": inspect.revision_sha,
                        "status": "downloading",
                        "progress": if total_bytes > 0 {
                            ((downloaded_total as f64 / total_bytes as f64).clamp(0.0, 0.99) * 10000.0).round() / 10000.0
                        } else { 0.0 },
                        "downloaded_bytes": downloaded_total,
                        "total_bytes": total_bytes.max(downloaded_total),
                        "speed_bytes_per_sec": (downloaded_total as f64 / now.duration_since(started).as_secs_f64().max(0.05)).round(),
                        "files_done": idx,
                        "files_total": files_total,
                    });
                    downloads
                        .update_snapshot(&inspect.repo_id, snap_val.clone())
                        .await;
                    event_bus.publish("download.progress", snap_val);
                    last_emit = now;
                }
            }
            file.flush()?;
            drop(file);

            let premature_eof = stream_err.is_none() && sib.size > 0 && file_bytes < sib.size;
            if let Some(err_msg) = stream_err.or_else(|| {
                premature_eof.then(|| {
                    format!(
                        "Stream ended early for {} ({file_bytes}/{} bytes)",
                        sib.rfilename, sib.size
                    )
                })
            }) {
                if bytes_this_attempt >= PROGRESS_RESET_BYTES {
                    consecutive_failures = 0;
                } else {
                    consecutive_failures += 1;
                }
                if consecutive_failures > MAX_FILE_RETRIES_NO_PROGRESS {
                    return Err(AppError::Internal(err_msg));
                }
                let delay_secs = (1_u64 << consecutive_failures.min(4)).min(12);
                warn!(
                    "{err_msg}; resuming from byte {file_bytes} (retry {consecutive_failures}/{MAX_FILE_RETRIES_NO_PROGRESS}) in {delay_secs}s"
                );
                tokio::time::sleep(Duration::from_secs(delay_secs)).await;
                continue;
            }

            replace_file_atomically(&incomplete, &target)?;
            break;
        }
    }

    fs::write(refs_dir.join("main"), &inspect.revision_sha)?;
    let actual_size = dir_size_bytes(&snap_dir);
    emit_progress("finalizing", downloaded_total, files_total, true, Instant::now(), last_emit);
    Ok((snap_dir, actual_size))
}

#[allow(clippy::too_many_arguments)]
async fn provision_model_runtime_after_download(
    repo_id: &str,
    revision_sha: &str,
    driver_id: &str,
    snap_dir: &Path,
    size_bytes: u64,
    settings: &Settings,
    hardware: &HardwareProfile,
    provisioner: &EnvProvisioner,
    runtime_provisioner: &RuntimeProvisioner,
    http_client: &reqwest::Client,
    event_bus: &EventBus,
    bundle_meta: Option<&Value>,
) {
    let registry = load_driver_registry(settings);
    let Some(driver) = registry.get(driver_id) else {
        return;
    };

    let emit_provisioning = || {
        let mut payload = json!({
            "repo_id": repo_id,
            "revision_sha": revision_sha,
            "status": "provisioning",
            "progress": 0.96,
            "downloaded_bytes": size_bytes,
            "total_bytes": size_bytes,
            "speed_bytes_per_sec": 0.0,
        });
        if let (Some(obj), Some(Value::Object(meta))) = (payload.as_object_mut(), bundle_meta) {
            for (k, v) in meta {
                obj.insert(k.clone(), v.clone());
            }
        }
        event_bus.publish("download.progress", payload);
    };

    if let Some(bin) = resolve_native_binary_for_driver(driver, Some(snap_dir), settings) {
        let needs =
            NativeRuntimeNeeds::resolve(&bin, &driver.manifest.id, repo_id, snap_dir);
        let missing_ort = needs.ort && resolve_ort_dylib(settings).is_none();
        let missing_espeak = needs.espeak && resolve_espeak_ng_dylib(settings).0.is_none();
        let missing_sea_g2p = needs.sea_g2p && {
            let (sl, sd) = resolve_sea_g2p_runtime(settings);
            sl.is_none() || sd.is_none()
        };
        let missing_moss = needs.moss && resolve_moss_codec_dir(settings).is_none();

        if !(missing_ort || missing_espeak || missing_sea_g2p || missing_moss) {
            return;
        }
        emit_provisioning();

        let mut runtime_err: Option<AppError> = None;
        if missing_ort
            && let Err(err) = runtime_provisioner
                .ensure_ort_dylib(http_client, settings, Some(event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && missing_espeak
            && let Err(err) = runtime_provisioner
                .ensure_espeak_ng_runtime(http_client, settings, Some(event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && missing_sea_g2p
            && let Err(err) = runtime_provisioner
                .ensure_sea_g2p_runtime(http_client, settings, Some(event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && missing_moss
            && let Err(err) = runtime_provisioner
                .ensure_moss_codec_runtime(http_client, settings, Some(event_bus))
                .await
        {
            runtime_err = Some(err);
        }

        if let Some(err) = runtime_err {
            warn!(
                "Pre-provisioning native runtime failed for {} ({}): {}",
                repo_id, driver.manifest.id, err
            );
            let local_fmt = detect_local_model_format(snap_dir);
            let python_compatible = can_python_adapter_load_format(&driver.manifest.id, local_fmt)
                && !is_vieneu_v3_q8_dir(snap_dir);
            let can_fallback_python = driver.manifest.runtime == "hybrid"
                && driver.adapter_path.is_some()
                && python_compatible;
            if can_fallback_python && !provisioner.is_env_ready(driver, hardware, None, settings)
                && let Err(py_err) = provisioner.ensure_env(driver, hardware, None, settings).await
            {
                warn!(
                    "Fallback Python env pre-provisioning failed for {} ({}): {}",
                    repo_id, driver.manifest.id, py_err
                );
            }
        }
        return;
    }

    if driver.manifest.runtime != "native"
        && !provisioner.is_env_ready(driver, hardware, Some(snap_dir), settings)
    {
        emit_provisioning();
        if let Err(err) = provisioner
            .ensure_env(driver, hardware, Some(snap_dir), settings)
            .await
        {
            warn!(
                "Pre-provisioning Python environment failed for {} ({}): {}",
                repo_id, driver.manifest.id, err
            );
        }
    }
}

/// Queue a single Hugging Face model install background job with security enforcement.
#[allow(clippy::too_many_arguments)]
pub async fn install_hf_model_job(
    repo_id: String,
    driver_override: Option<String>,
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
    settings: Settings,
    db: Database,
    event_bus: EventBus,
    hardware: HardwareProfile,
    queue: PriorityJobQueue,
    downloads: DownloadRegistry,
    provisioner: EnvProvisioner,
    runtime_provisioner: RuntimeProvisioner,
    http_client: reqwest::Client,
) -> Result<String, AppError> {
    let endpoint = resolve_hf_endpoint(settings.hf_endpoint.as_deref());
    let eff_token = hf_token.or_else(|| settings.hf_token.clone());
    let inspect = inspect_repo(
        &http_client,
        &endpoint,
        &repo_id,
        &hardware,
        eff_token.as_deref(),
    )
    .await?;
    if inspect.security.requires_trust_remote_code && !trust_remote_code_approved {
        return Err(AppError::BadRequest(format!(
            "Repository '{}' requires explicit trust_remote_code approval before download",
            inspect.repo_id
        )));
    }
    let driver_id = driver_override
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| inspect.recommended_driver.clone());
    if driver_id == "onnx-gguf" {
        return Err(AppError::BadRequest(format!(
            "Repository '{}' only provides generic GGUF/ONNX weights without a supported Voice Studio adapter. Please install the official PyTorch/Safetensors or curated variant instead.",
            inspect.repo_id
        )));
    }
    let allow_patterns: Vec<&'static str> =
        resolve_catalog_allow_patterns(&inspect.repo_id, &hardware).to_vec();

    let canonical_repo = inspect.repo_id.clone();
    let initial_snap = json!({
        "repo_id": canonical_repo,
        "revision_sha": inspect.revision_sha,
        "status": "downloading",
        "progress": 0.0,
        "downloaded_bytes": 0,
        "total_bytes": inspect.estimated_disk_bytes,
        "speed_bytes_per_sec": 0.0,
        "files_done": 0,
        "files_total": inspect.siblings.len(),
    });
    let reg_token = downloads
        .register_active(
            &canonical_repo,
            initial_snap,
            ResumeSpec::Single {
                repo_id: canonical_repo.clone(),
                driver_override,
                trust_remote_code_approved,
                hf_token: eff_token.clone(),
            },
            settings.hf_home.clone(),
            None,
        )
        .await;

    let dl_reg = downloads.clone();
    let bus = event_bus.clone();
    let repo_for_job = canonical_repo.clone();
    let job = queue
        .submit_background(
            "hf_install",
            json!({ "repo_id": canonical_repo, "driver_id": driver_id }),
            Some(format!("hf_install:{canonical_repo}")),
            move || async move {
                let outcome = download_repo_snapshot(
                    &http_client,
                    &endpoint,
                    &inspect,
                    &settings.hf_home,
                    eff_token.as_deref(),
                    &allow_patterns,
                    &dl_reg,
                    &bus,
                    None,
                    None,
                )
                .await;
                let cancel_reason = dl_reg.unregister_active(&repo_for_job, reg_token).await;
                if let Some(reason) = cancel_reason {
                    return Err(format!("Download {reason}"));
                }
                let (snap_dir, size_bytes) = match outcome {
                    Ok(v) => v,
                    Err(err) => {
                        let msg = err.to_string();
                        emit_download_failed(&bus, &inspect.repo_id, &inspect.revision_sha, &msg, None);
                        return Err(msg);
                    }
                };
                let file_hashes = build_file_hashes_map(&inspect.siblings, &allow_patterns);
                let meta_json = json!({
                    "pipeline_tag": inspect.pipeline_tag,
                    "tags": inspect.tags,
                    "security": inspect.security,
                    "file_hashes": file_hashes,
                    "last_modified": inspect.last_modified,
                })
                .to_string();
                let saved = match db
                    .upsert_model(NewModel {
                        hf_repo_id: &inspect.repo_id,
                        revision_sha: &inspect.revision_sha,
                        task_type: if inspect.task_type == "unknown" {
                            "tts"
                        } else {
                            &inspect.task_type
                        },
                        driver_id: &driver_id,
                        local_path: &snap_dir.to_string_lossy(),
                        size_bytes: size_bytes as i64,
                        trust_remote_code_approved,
                        status: "ready",
                        metadata_json: &meta_json,
                    })
                    .await
                {
                    Ok(m) => m,
                    Err(err) => {
                        let msg = err.to_string();
                        emit_download_failed(&bus, &inspect.repo_id, &inspect.revision_sha, &msg, None);
                        return Err(msg);
                    }
                };

                provision_model_runtime_after_download(
                    &inspect.repo_id,
                    &inspect.revision_sha,
                    &driver_id,
                    &snap_dir,
                    size_bytes,
                    &settings,
                    &hardware,
                    &provisioner,
                    &runtime_provisioner,
                    &http_client,
                    &bus,
                    None,
                )
                .await;

                bus.publish(
                    "download.progress",
                    json!({
                        "repo_id": inspect.repo_id,
                        "revision_sha": inspect.revision_sha,
                        "status": "completed",
                        "progress": 1.0,
                        "downloaded_bytes": size_bytes,
                        "total_bytes": size_bytes,
                        "speed_bytes_per_sec": 0.0,
                        "model_id": saved.id,
                    }),
                );
                Ok(json!({ "model_id": saved.id, "repo_id": saved.hf_repo_id }))
            },
        )
        .await;

    downloads.attach_job_id(&canonical_repo, reg_token, job.id.clone()).await;
    Ok(job.id)
}

/// Queue a sequential multi-repo bundle download job.
#[allow(clippy::too_many_arguments)]
pub async fn install_bundle_job(
    plan: Vec<Value>,
    bundle_id: String,
    bundle_name: String,
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
    settings: Settings,
    db: Database,
    event_bus: EventBus,
    hardware: HardwareProfile,
    queue: PriorityJobQueue,
    downloads: DownloadRegistry,
    provisioner: EnvProvisioner,
    runtime_provisioner: RuntimeProvisioner,
    http_client: reqwest::Client,
) -> Result<String, AppError> {
    if plan.is_empty() {
        return Err(AppError::BadRequest("Install plan is empty".into()));
    }
    let endpoint = resolve_hf_endpoint(settings.hf_endpoint.as_deref());
    let eff_token = hf_token.or_else(|| settings.hf_token.clone());
    let first_repo = plan[0]
        .get("repo_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let reg_token = downloads
        .register_active(
            &first_repo,
            json!({
                "repo_id": first_repo,
                "bundle_id": bundle_id,
                "bundle_name": bundle_name,
                "bundle_step": 1,
                "bundle_total": plan.len(),
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": 0,
                "speed_bytes_per_sec": 0.0,
            }),
            ResumeSpec::Bundle {
                bundle_id: bundle_id.clone(),
                bundle_name: bundle_name.clone(),
                plan: plan.clone(),
                trust_remote_code_approved,
                hf_token: eff_token.clone(),
            },
            settings.hf_home.clone(),
            None,
        )
        .await;

    let dl_reg = downloads.clone();
    let bus = event_bus.clone();
    let total = plan.len();
    let first_for_cleanup = first_repo.clone();
    let job = queue
        .submit_background(
            "hf_bundle_install",
            json!({ "bundle_id": bundle_id, "bundle_name": bundle_name, "count": total }),
            Some(format!("hf_bundle:{bundle_id}")),
            move || async move {
                let mut installed_ids = Vec::new();
                let res: Result<Value, String> = async {
                    for (idx, item) in plan.iter().enumerate() {
                        let Some(repo_id) = item.get("repo_id").and_then(Value::as_str) else {
                            continue;
                        };
                        let inspect = inspect_repo(
                            &http_client,
                            &endpoint,
                            repo_id,
                            &hardware,
                            eff_token.as_deref(),
                        )
                        .await
                        .map_err(|e| e.to_string())?;
                        if inspect.security.requires_trust_remote_code && !trust_remote_code_approved {
                            return Err(format!(
                                "Repository '{}' requires explicit trust_remote_code approval",
                                inspect.repo_id
                            ));
                        }
                        let allow_patterns: Vec<&'static str> =
                            resolve_catalog_allow_patterns(&inspect.repo_id, &hardware).to_vec();
                        let bmeta = json!({
                            "bundle_id": bundle_id,
                            "bundle_name": bundle_name,
                            "bundle_step": idx + 1,
                            "bundle_total": total,
                        });
                        let (snap_dir, size_bytes) = match download_repo_snapshot(
                            &http_client,
                            &endpoint,
                            &inspect,
                            &settings.hf_home,
                            eff_token.as_deref(),
                            &allow_patterns,
                            &dl_reg,
                            &bus,
                            Some(&bmeta),
                            None,
                        )
                        .await
                        {
                            Ok(v) => v,
                            Err(err) => {
                                let msg = err.to_string();
                                if dl_reg.cancel_reason(&inspect.repo_id).await.is_none() {
                                    emit_download_failed(
                                        &bus,
                                        &inspect.repo_id,
                                        &inspect.revision_sha,
                                        &msg,
                                        Some(&bmeta),
                                    );
                                }
                                return Err(msg);
                            }
                        };
                        let file_hashes = build_file_hashes_map(&inspect.siblings, &allow_patterns);
                        let meta_json = json!({
                            "pipeline_tag": inspect.pipeline_tag,
                            "tags": inspect.tags,
                            "security": inspect.security,
                            "file_hashes": file_hashes,
                            "last_modified": inspect.last_modified,
                        })
                        .to_string();
                        let saved = db
                            .upsert_model(NewModel {
                                hf_repo_id: &inspect.repo_id,
                                revision_sha: &inspect.revision_sha,
                                task_type: if inspect.task_type == "unknown" {
                                    "tts"
                                } else {
                                    &inspect.task_type
                                },
                                driver_id: &inspect.recommended_driver,
                                local_path: &snap_dir.to_string_lossy(),
                                size_bytes: size_bytes as i64,
                                trust_remote_code_approved,
                                status: "ready",
                                metadata_json: &meta_json,
                            })
                            .await
                            .map_err(|e| e.to_string())?;
                        provision_model_runtime_after_download(
                            &inspect.repo_id,
                            &inspect.revision_sha,
                            &inspect.recommended_driver,
                            &snap_dir,
                            size_bytes,
                            &settings,
                            &hardware,
                            &provisioner,
                            &runtime_provisioner,
                            &http_client,
                            &bus,
                            Some(&bmeta),
                        )
                        .await;
                        installed_ids.push(saved.id.clone());
                        bus.publish(
                            "download.progress",
                            json!({
                                "bundle_id": bundle_id,
                                "bundle_name": bundle_name,
                                "bundle_step": idx + 1,
                                "bundle_total": total,
                                "repo_id": inspect.repo_id,
                                "status": "completed",
                                "progress": 1.0,
                                "downloaded_bytes": size_bytes,
                                "total_bytes": size_bytes,
                                "speed_bytes_per_sec": 0.0,
                                "model_id": saved.id,
                            }),
                        );
                    }
                    Ok(json!({ "bundle_id": bundle_id, "installed_model_ids": installed_ids }))
                }
                .await;
                let _ = dl_reg.unregister_active(&first_for_cleanup, reg_token).await;
                res
            },
        )
        .await;
    downloads.attach_job_id(&first_repo, reg_token, job.id.clone()).await;
    Ok(job.id)
}

fn dir_has_weights(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file()
                && let Some(name) = p.file_name().and_then(|n| n.to_str())
            {
                let lower = name.to_ascii_lowercase();
                if !NON_WEIGHT_AUX_FILENAMES.contains(&lower.as_str())
                    && CACHE_WEIGHT_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn collect_relative_files(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = fs::read_dir(&cur) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(rel) = p.strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out
}

fn resolve_reconciled_model_driver(
    model: &ModelRow,
    registry: &HashMap<String, DriverSpec>,
    hw: &HardwareProfile,
) -> Option<(String, String)> {
    let model_dir = Path::new(&model.local_path);
    if !model_dir.is_dir() {
        return None;
    }
    let files = collect_relative_files(model_dir);
    let cfg_data: Value = fs::read_to_string(model_dir.join("config.json"))
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_else(|| json!({}));
    let (recommended_driver, _) = select_driver(&model.hf_repo_id, &files, &[], &cfg_data, hw);
    if recommended_driver == model.driver_id || !registry.contains_key(&recommended_driver) {
        return None;
    }
    let driver_missing = !registry.contains_key(&model.driver_id);
    let curated_upgrade = find_catalog_entry(&model.hf_repo_id).is_some();
    let unsupported_transformers = model.driver_id == "transformers"
        && cfg_data.as_object().is_some_and(|o| !o.is_empty())
        && !is_supported_transformers_config(&model.task_type, &cfg_data);
    if !(driver_missing || curated_upgrade || unsupported_transformers) {
        return None;
    }
    let detected_task = classify_task(&model.hf_repo_id, None, &[], &cfg_data);
    let next_task = if detected_task == "unknown" {
        model.task_type.clone()
    } else {
        detected_task
    };
    Some((next_task, recommended_driver))
}

/// Repair stale or removed `driver_id` assignments on installed models at engine startup.
pub async fn reconcile_installed_models_on_startup(
    settings: &Settings,
    db: &Database,
    hw: &HardwareProfile,
) -> usize {
    let registry = load_driver_registry(settings);
    if registry.is_empty() {
        return 0;
    }
    let Ok(models) = db.list_models().await else {
        return 0;
    };
    let mut repaired = 0usize;
    for model in &models {
        if let Some((next_task, next_driver)) = resolve_reconciled_model_driver(model, &registry, hw)
            && db
                .update_model_driver_and_task(&model.id, &next_task, &next_driver)
                .await
                .is_ok()
        {
            info!(
                "Reconciled model {} driver {} -> {} (task {})",
                model.hf_repo_id, model.driver_id, next_driver, next_task
            );
            repaired += 1;
        }
    }
    repaired
}

/// Download missing lightweight native runtimes (`ORT`, `espeak-ng`, `SEA-G2P`, `MOSS Codec`)
/// in the background for already-installed native models. Never provisions Python `uv` venvs.
pub async fn prewarm_native_runtimes_for_installed_models(
    settings: Settings,
    db: Database,
    runtime_provisioner: RuntimeProvisioner,
    http_client: reqwest::Client,
    event_bus: EventBus,
) {
    let disabled = std::env::var("VOICE_STUDIO_DISABLE_RUNTIME_DOWNLOAD")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    if disabled {
        return;
    }
    let registry = load_driver_registry(&settings);
    let Ok(models) = db.list_models().await else {
        return;
    };

    let mut need_ort = false;
    let mut need_espeak = false;
    let mut need_sea_g2p = false;
    let mut need_moss = false;

    for model in &models {
        let model_dir = Path::new(&model.local_path);
        if !model_dir.is_dir() {
            continue;
        }
        let Some(driver) = registry.get(&model.driver_id) else {
            continue;
        };
        let Some(bin) = resolve_native_binary_for_driver(driver, Some(model_dir), &settings) else {
            continue;
        };
        let needs =
            NativeRuntimeNeeds::resolve(&bin, &driver.manifest.id, &model.hf_repo_id, model_dir);
        need_ort |= needs.ort;
        need_espeak |= needs.espeak;
        need_sea_g2p |= needs.sea_g2p;
        need_moss |= needs.moss;
    }

    if need_ort && resolve_ort_dylib(&settings).is_none()
        && let Err(err) = runtime_provisioner
            .ensure_ort_dylib(&http_client, &settings, Some(&event_bus))
            .await
    {
        warn!("Background ORT runtime pre-warm failed: {err}");
    }
    if need_espeak && resolve_espeak_ng_dylib(&settings).0.is_none()
        && let Err(err) = runtime_provisioner
            .ensure_espeak_ng_runtime(&http_client, &settings, Some(&event_bus))
            .await
    {
        warn!("Background espeak-ng runtime pre-warm failed: {err}");
    }
    if need_sea_g2p {
        let (sl, sd) = resolve_sea_g2p_runtime(&settings);
        if (sl.is_none() || sd.is_none())
            && let Err(err) = runtime_provisioner
                .ensure_sea_g2p_runtime(&http_client, &settings, Some(&event_bus))
                .await
        {
            warn!("Background SEA-G2P runtime pre-warm failed: {err}");
        }
    }
    if need_moss && resolve_moss_codec_dir(&settings).is_none()
        && let Err(err) = runtime_provisioner
            .ensure_moss_codec_runtime(&http_client, &settings, Some(&event_bus))
            .await
    {
        warn!("Background MOSS Codec runtime pre-warm failed: {err}");
    }
}

/// Check all installed models against Hugging Face Hub to detect newer revisions and delta sizes.
pub async fn check_installed_model_updates(
    settings: &Settings,
    db: &Database,
    hw: &HardwareProfile,
    http_client: &reqwest::Client,
) -> Result<Value, AppError> {
    let models = db.list_models().await?;
    let endpoint = resolve_hf_endpoint(settings.hf_endpoint.as_deref());
    let token = settings.hf_token.clone();
    let sem = Arc::new(Semaphore::new(4));
    let mut set = JoinSet::new();

    for model in models {
        let permit = sem.clone();
        let client = http_client.clone();
        let ep = endpoint.clone();
        let tok = token.clone();
        let hw_clone = hw.clone();
        set.spawn(async move {
            let Ok(_guard) = permit.acquire_owned().await else {
                return None;
            };
            let inspect_res = tokio::time::timeout(
                Duration::from_secs(15),
                inspect_repo(&client, &ep, &model.hf_repo_id, &hw_clone, tok.as_deref()),
            )
            .await;
            let inspect = match inspect_res {
                Ok(Ok(res)) => res,
                Ok(Err(err)) => {
                    return Some(json!({
                        "model_id": model.id,
                        "repo_id": model.hf_repo_id,
                        "current_sha": model.revision_sha,
                        "latest_sha": Value::Null,
                        "has_update": false,
                        "changed_files_count": 0,
                        "delta_download_bytes": 0,
                        "requires_new_trust_approval": false,
                        "last_modified": Value::Null,
                        "error": err.to_string(),
                    }));
                }
                Err(_) => {
                    return Some(json!({
                        "model_id": model.id,
                        "repo_id": model.hf_repo_id,
                        "current_sha": model.revision_sha,
                        "latest_sha": Value::Null,
                        "has_update": false,
                        "changed_files_count": 0,
                        "delta_download_bytes": 0,
                        "requires_new_trust_approval": false,
                        "last_modified": Value::Null,
                        "error": "timeout",
                    }));
                }
            };

            let has_update = inspect.revision_sha != model.revision_sha
                && !(inspect.revision_sha == "main" && model.revision_sha == "main");
            let mut changed_files_count = 0_usize;
            let mut delta_download_bytes = 0_u64;
            if has_update {
                let allow_patterns: Vec<&'static str> =
                    resolve_catalog_allow_patterns(&inspect.repo_id, &hw_clone).to_vec();
                let prev_hashes = parse_saved_file_hashes(&model.metadata_json);
                let prev_dir = Path::new(&model.local_path);
                for sib in &inspect.siblings {
                    if sib.rfilename.starts_with('/')
                        || sib.rfilename.split('/').any(|p| p == "..")
                        || !is_allowed_file(&sib.rfilename, &allow_patterns)
                    {
                        continue;
                    }
                    let unchanged = if let (Some(hashes), Some(fp)) =
                        (prev_hashes.as_ref(), sibling_fingerprint(sib))
                    {
                        hashes.get(&sib.rfilename).is_some_and(|h| h == fp)
                    } else {
                        let local_f = prev_dir.join(&sib.rfilename);
                        local_f.is_file()
                            && sib.size > 0
                            && local_f.metadata().is_ok_and(|m| m.len() == sib.size)
                    };
                    if !unchanged {
                        changed_files_count += 1;
                        delta_download_bytes = delta_download_bytes.saturating_add(sib.size);
                    }
                }
            }
            let requires_new_trust_approval =
                inspect.security.requires_trust_remote_code && !model.trust_remote_code_approved;

            Some(json!({
                "model_id": model.id,
                "repo_id": model.hf_repo_id,
                "current_sha": model.revision_sha,
                "latest_sha": inspect.revision_sha,
                "has_update": has_update,
                "changed_files_count": changed_files_count,
                "delta_download_bytes": delta_download_bytes,
                "requires_new_trust_approval": requires_new_trust_approval,
                "last_modified": inspect.last_modified,
                "error": Value::Null,
            }))
        });
    }

    let mut items = Vec::new();
    while let Some(joined) = set.join_next().await {
        if let Ok(Some(item)) = joined {
            items.push(item);
        }
    }
    items.sort_by_key(|item| {
        let has = item.get("has_update").and_then(Value::as_bool).unwrap_or(false);
        let repo = item.get("repo_id").and_then(Value::as_str).unwrap_or("").to_string();
        (!has, repo)
    });
    let updates_available = items
        .iter()
        .filter(|i| i.get("has_update").and_then(Value::as_bool).unwrap_or(false))
        .count();

    Ok(json!({
        "checked_at": Utc::now().to_rfc3339(),
        "updates_available": updates_available,
        "items": items,
    }))
}

/// Queue a delta update for an installed Hugging Face model, safely preserving ID & user data.
pub async fn update_installed_model_job(
    model_id: String,
    trust_remote_code_approved: bool,
    hf_token: Option<String>,
    state: Arc<AppState>,
) -> Result<Value, AppError> {
    let existing = state
        .db
        .get_model(&model_id)
        .await?
        .ok_or_else(|| AppError::NotFound("Model not found".into()))?;
    let cfg = state.settings.read().await.clone();
    let endpoint = resolve_hf_endpoint(cfg.hf_endpoint.as_deref());
    let eff_token = hf_token.or_else(|| cfg.hf_token.clone());

    let inspect = inspect_repo(
        &state.http_client,
        &endpoint,
        &existing.hf_repo_id,
        &state.hardware,
        eff_token.as_deref(),
    )
    .await?;

    if inspect.security.requires_trust_remote_code
        && !existing.trust_remote_code_approved
        && !trust_remote_code_approved
    {
        return Err(AppError::BadRequest(format!(
            "Repository '{}' requires explicit trust_remote_code approval before update",
            inspect.repo_id
        )));
    }

    let prev_dir = PathBuf::from(&existing.local_path);
    if inspect.revision_sha == existing.revision_sha && prev_dir.is_dir() {
        return Ok(json!({
            "status": "up_to_date",
            "model_id": existing.id,
            "repo_id": existing.hf_repo_id,
            "revision_sha": existing.revision_sha,
        }));
    }

    let allow_patterns: Vec<&'static str> =
        resolve_catalog_allow_patterns(&inspect.repo_id, &state.hardware).to_vec();
    let prev_hashes = parse_saved_file_hashes(&existing.metadata_json);
    let canonical_repo = existing.hf_repo_id.clone();
    let approved_flag = existing.trust_remote_code_approved || trust_remote_code_approved;

    let reg_token = state
        .downloads
        .register_active(
            &canonical_repo,
            json!({
                "repo_id": canonical_repo,
                "revision_sha": inspect.revision_sha,
                "status": "downloading",
                "progress": 0.0,
                "downloaded_bytes": 0,
                "total_bytes": inspect.estimated_disk_bytes,
                "speed_bytes_per_sec": 0.0,
                "is_update": true,
            }),
            ResumeSpec::Single {
                repo_id: canonical_repo.clone(),
                driver_override: Some(existing.driver_id.clone()),
                trust_remote_code_approved: approved_flag,
                hf_token: eff_token.clone(),
            },
            cfg.hf_home.clone(),
            None,
        )
        .await;

    let st = state.clone();
    let repo_for_job = canonical_repo.clone();
    let existing_for_job = existing.clone();
    let job = state
        .queue
        .submit_background(
            "hf_update",
            json!({ "model_id": existing.id, "repo_id": canonical_repo }),
            Some(format!("hf_update:{canonical_repo}")),
            move || async move {
                let outcome = download_repo_snapshot(
                    &st.http_client,
                    &endpoint,
                    &inspect,
                    &cfg.hf_home,
                    eff_token.as_deref(),
                    &allow_patterns,
                    &st.downloads,
                    &st.event_bus,
                    None,
                    prev_dir
                        .is_dir()
                        .then_some((prev_dir.as_path(), prev_hashes.as_ref())),
                )
                .await;
                let cancel_reason = st
                    .downloads
                    .unregister_active(&repo_for_job, reg_token)
                    .await;
                if let Some(reason) = cancel_reason {
                    return Err(format!("Update {reason}"));
                }
                let (snap_dir, size_bytes) = match outcome {
                    Ok(v) => v,
                    Err(err) => {
                        let msg = err.to_string();
                        emit_download_failed(
                            &st.event_bus,
                            &repo_for_job,
                            &inspect.revision_sha,
                            &msg,
                            None,
                        );
                        return Err(msg);
                    }
                };

                let was_loaded = st
                    .pool
                    .get_loaded_worker(&existing_for_job.id)
                    .await
                    .is_some();
                if was_loaded {
                    let _ = st.pool.unload_model(&existing_for_job.id).await;
                }

                let file_hashes = build_file_hashes_map(&inspect.siblings, &allow_patterns);
                let meta_json = json!({
                    "pipeline_tag": inspect.pipeline_tag,
                    "tags": inspect.tags,
                    "security": inspect.security,
                    "file_hashes": file_hashes,
                    "last_modified": inspect.last_modified,
                })
                .to_string();
                let next_driver = if inspect.recommended_driver.is_empty() {
                    existing_for_job.driver_id.as_str()
                } else {
                    inspect.recommended_driver.as_str()
                };
                let next_task = if inspect.task_type == "unknown" {
                    existing_for_job.task_type.as_str()
                } else {
                    inspect.task_type.as_str()
                };

                let saved = st
                    .db
                    .upsert_model(NewModel {
                        hf_repo_id: &existing_for_job.hf_repo_id,
                        revision_sha: &inspect.revision_sha,
                        task_type: next_task,
                        driver_id: next_driver,
                        local_path: &snap_dir.to_string_lossy(),
                        size_bytes: size_bytes as i64,
                        trust_remote_code_approved: approved_flag,
                        status: "ready",
                        metadata_json: &meta_json,
                    })
                    .await
                    .map_err(|e| e.to_string())?;

                provision_model_runtime_after_download(
                    &saved.hf_repo_id,
                    &saved.revision_sha,
                    &saved.driver_id,
                    &snap_dir,
                    size_bytes,
                    &cfg,
                    &st.hardware,
                    &st.provisioner,
                    &st.runtime_provisioner,
                    &st.http_client,
                    &st.event_bus,
                    None,
                )
                .await;

                // Remove old snapshot only when it is a sibling folder inside `<repo>/snapshots/`.
                if prev_dir != snap_dir
                    && prev_dir.is_dir()
                    && prev_dir.parent().is_some()
                    && prev_dir.parent() == snap_dir.parent()
                    && let Err(err) = fs::remove_dir_all(&prev_dir)
                {
                    warn!(
                        "Could not remove old snapshot {}: {err}",
                        prev_dir.display()
                    );
                }

                if saved.task_type.eq_ignore_ascii_case("tts") {
                    let _ = sync_model_preset_voices(&st.db, &saved, &cfg, Some(&st.pool)).await;
                }

                let mut reloaded = false;
                if was_loaded {
                    let registry = load_driver_registry(&cfg);
                    if let Some(driver) = registry.get(&saved.driver_id) {
                        match acquire_driver_worker(&st, &saved, driver, &saved.task_type).await {
                            Ok(_) => reloaded = true,
                            Err(err) => warn!(
                                "Updated model {} could not reload automatically: {err}",
                                saved.hf_repo_id
                            ),
                        }
                    }
                }

                st.event_bus.publish(
                    "download.progress",
                    json!({
                        "repo_id": saved.hf_repo_id,
                        "revision_sha": saved.revision_sha,
                        "status": "completed",
                        "progress": 1.0,
                        "downloaded_bytes": size_bytes,
                        "total_bytes": size_bytes,
                        "speed_bytes_per_sec": 0.0,
                        "model_id": saved.id,
                        "updated": true,
                        "reloaded": reloaded,
                    }),
                );
                Ok(json!({
                    "model_id": saved.id,
                    "repo_id": saved.hf_repo_id,
                    "revision_sha": saved.revision_sha,
                    "reloaded": reloaded,
                }))
            },
        )
        .await;

    state
        .downloads
        .attach_job_id(&canonical_repo, reg_token, job.id.clone())
        .await;
    Ok(json!({
        "status": "queued",
        "job_id": job.id,
        "model_id": existing.id,
        "repo_id": canonical_repo,
    }))
}

/// Reconcile SQLite models table with local `HF_HOME` cache snapshots.
pub async fn sync_local_hf_cache_report(
    settings: &Settings,
    db: &Database,
    hw: &HardwareProfile,
) -> Result<Value, AppError> {
    let existing = db.list_models().await?;
    let registry = load_driver_registry(settings);
    let mut pruned = Vec::new();
    let mut known_variants = HashSet::new();
    let mut repaired: Vec<Value> = Vec::new();

    for m in &existing {
        let p = Path::new(&m.local_path);
        if !p.is_dir() || !dir_has_weights(p) {
            let _ = db.delete_model(&m.id).await?;
            pruned.push(json!({ "id": m.id, "hf_repo_id": m.hf_repo_id }));
        } else {
            known_variants.extend(repo_id_variants(&m.hf_repo_id));
            if !registry.is_empty()
                && let Some((next_task, next_driver)) = resolve_reconciled_model_driver(m, &registry, hw)
                && db
                    .update_model_driver_and_task(&m.id, &next_task, &next_driver)
                    .await
                    .is_ok()
            {
                repaired.push(json!({
                    "id": m.id,
                    "hf_repo_id": m.hf_repo_id,
                    "old_driver_id": m.driver_id,
                    "new_driver_id": next_driver,
                }));
            }
        }
    }

    let mut discovered = Vec::new();
    let mut skipped = Vec::new();

    for cache_root in [settings.hf_home.join("hub"), settings.hf_home.clone()] {
        let Ok(entries) = fs::read_dir(&cache_root) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir_name = entry.file_name().to_string_lossy().into_owned();
            let Some(encoded_repo) = dir_name.strip_prefix("models--") else {
                continue;
            };
            let Some((owner, repo)) = encoded_repo.split_once("--") else {
                continue;
            };
            let repo_id = format!("{owner}/{repo}");
            if known_variants.contains(&repo_id.to_ascii_lowercase()) {
                continue;
            }
            if is_auxiliary_audio_repo(&repo_id) {
                skipped.push(json!({ "repo_id": repo_id, "reason": "auxiliary_repo" }));
                continue;
            }
            let snaps_dir = entry.path().join("snapshots");
            let Ok(snap_entries) = fs::read_dir(&snaps_dir) else {
                continue;
            };
            let Some(snap) = snap_entries
                .flatten()
                .map(|e| e.path())
                .find(|p| p.is_dir() && dir_has_weights(p))
            else {
                continue;
            };
            let revision = snap
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("main")
                .to_string();
            let files = collect_relative_files(&snap);
            let cfg_data: Value = fs::read_to_string(snap.join("config.json"))
                .ok()
                .and_then(|raw| serde_json::from_str(&raw).ok())
                .unwrap_or_else(|| json!({}));
            let task_type = classify_task(&repo_id, None, &[], &cfg_data);
            if task_type == "unknown" {
                skipped.push(json!({ "repo_id": repo_id, "reason": "non_audio_or_unknown" }));
                continue;
            }
            let (driver_id, _) = select_driver(&repo_id, &files, &[], &cfg_data, hw);
            if driver_id == "transformers"
                && cfg_data.as_object().is_some_and(|o| !o.is_empty())
                && !is_supported_transformers_config(&task_type, &cfg_data)
            {
                skipped.push(json!({ "repo_id": repo_id, "reason": "unsupported_architecture" }));
                continue;
            }
            if driver_id == "mlx-audio"
                && !is_supported_mlx_audio_config(&cfg_data)
                && find_catalog_entry(&repo_id).is_none()
                && !repo_id.to_ascii_lowercase().contains("orpheus")
            {
                skipped.push(json!({ "repo_id": repo_id, "reason": "non_audio_mlx" }));
                continue;
            }
            let security = build_security_report(&files, &cfg_data);
            let size_bytes = dir_size_bytes(&snap) as i64;
            let meta_json = json!({ "security": security, "source": "local_cache_rescan" }).to_string();
            let saved = db
                .upsert_model(NewModel {
                    hf_repo_id: &repo_id,
                    revision_sha: &revision,
                    task_type: &task_type,
                    driver_id: &driver_id,
                    local_path: &snap.to_string_lossy(),
                    size_bytes,
                    trust_remote_code_approved: false,
                    status: "ready",
                    metadata_json: &meta_json,
                })
                .await?;
            known_variants.extend(repo_id_variants(&repo_id));
            discovered.push(json!({
                "id": saved.id,
                "hf_repo_id": saved.hf_repo_id,
                "task_type": saved.task_type,
                "driver_id": saved.driver_id,
            }));
        }
    }

    Ok(json!({
        "discovered": discovered,
        "repaired": repaired,
        "pruned": pruned,
        "skipped": skipped,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn reconcile_installed_models_repairs_stale_driver_id() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::connect(&dir.path().join("studio.db")).await.unwrap();
        db.init_schema().await.unwrap();

        let snap_dir = dir.path().join("vieneu_snap");
        fs::create_dir_all(snap_dir.join("onnx")).unwrap();
        fs::write(snap_dir.join("onnx").join("backbone.onnx"), b"onnx").unwrap();
        fs::write(
            snap_dir.join("config.json"),
            r#"{"model_type":"vieneu_v3"}"#,
        )
        .unwrap();

        let model = db
            .insert_model(
                "pnnbao-ump/VieNeu-TTS-v3-Turbo",
                "main",
                "tts",
                "legacy-removed-driver",
                &snap_dir.to_string_lossy(),
                1024,
                "ready",
            )
            .await
            .unwrap();

        let mut settings = Settings::for_dirs(dir.path().join("data"), dir.path().join("hf"));
        settings.drivers_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../services/engine/drivers");
        let hw = HardwareProfile {
            os: "darwin".to_string(),
            arch: "arm64".to_string(),
            accelerators: vec!["mps".to_string(), "cpu".to_string()],
            preferred_device: "mps".to_string(),
            preferred_drivers: vec![],
            total_ram_bytes: 24 * 1024 * 1024 * 1024,
            available_ram_bytes: 16 * 1024 * 1024 * 1024,
            vram_bytes: None,
            cuda_compute_cap: None,
            recommended_slot_mode: "dual".to_string(),
        };

        let repaired = reconcile_installed_models_on_startup(&settings, &db, &hw).await;
        assert_eq!(repaired, 1);

        let updated = db.get_model(&model.id).await.unwrap().unwrap();
        assert_eq!(updated.driver_id, "vieneu-tts");

        // Verify community VieNeu-TTS fine-tune misrouted to `transformers` auto-heals.
        let comm_dir = dir.path().join("hf").join("ngoc-huyen-vbee");
        fs::create_dir_all(&comm_dir).unwrap();
        fs::write(comm_dir.join("model.safetensors"), b"weights").unwrap();
        fs::write(comm_dir.join("voices.json"), b"{}").unwrap();
        fs::write(comm_dir.join("config.json"), r#"{"model_type":"qwen2"}"#).unwrap();
        let comm_model = db
            .insert_model(
                "NCQ30M/ngoc-huyen-vbee",
                "main",
                "tts",
                "transformers",
                &comm_dir.to_string_lossy(),
                1024,
                "ready",
            )
            .await
            .unwrap();
        let repaired_comm = reconcile_installed_models_on_startup(&settings, &db, &hw).await;
        assert_eq!(repaired_comm, 1);
        let comm_updated = db.get_model(&comm_model.id).await.unwrap().unwrap();
        assert_eq!(comm_updated.driver_id, "vieneu-tts");

        db.close().await;
    }

    #[test]
    fn delta_snapshot_reuse_hardlinks_matching_hash_and_skips_changed() {
        let dir = tempfile::tempdir().unwrap();
        let prev_dir = dir.path().join("snap_old");
        let next_dir = dir.path().join("snap_new");
        fs::create_dir_all(&prev_dir).unwrap();
        fs::create_dir_all(&next_dir).unwrap();

        let payload_unchanged = b"same-model-weights-data";
        let payload_changed = b"old-config-json";
        fs::write(prev_dir.join("model.bin"), payload_unchanged).unwrap();
        fs::write(prev_dir.join("config.json"), payload_changed).unwrap();
        let real_sha = sha256_file_hex(&prev_dir.join("model.bin")).unwrap();

        let mut saved_hashes = HashMap::new();
        saved_hashes.insert("config.json".to_string(), "blob-old".to_string());

        let unchanged_sib = HFSibling {
            rfilename: "model.bin".to_string(),
            size: payload_unchanged.len() as u64,
            blob_id: None,
            lfs_sha256: Some(real_sha),
        };
        let changed_sib = HFSibling {
            rfilename: "config.json".to_string(),
            size: payload_changed.len() as u64,
            blob_id: Some("blob-new".to_string()),
            lfs_sha256: None,
        };

        assert!(try_reuse_from_previous_snapshot(
            &prev_dir,
            Some(&saved_hashes),
            &unchanged_sib,
            &next_dir.join("model.bin"),
        ));
        assert_eq!(fs::read(next_dir.join("model.bin")).unwrap(), payload_unchanged);

        assert!(!try_reuse_from_previous_snapshot(
            &prev_dir,
            Some(&saved_hashes),
            &changed_sib,
            &next_dir.join("config.json"),
        ));
        assert!(!next_dir.join("config.json").exists());
    }

    #[test]
    fn replace_file_atomically_overwrites_existing_destination() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("file.incomplete");
        let dst = dir.path().join("file.onnx");
        fs::write(&dst, b"old-content").unwrap();
        fs::write(&src, b"new-content").unwrap();
        replace_file_atomically(&src, &dst).unwrap();
        assert!(!src.exists());
        assert_eq!(fs::read(&dst).unwrap(), b"new-content");
    }

    #[tokio::test]
    async fn download_repo_snapshot_resumes_after_mid_stream_drop() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let full_payload: Vec<u8> = (0..16_384_usize).map(|i| (i % 251) as u8).collect();
        let split_at = full_payload.len() / 2;
        let server_payload = full_payload.clone();

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Request 1: send declared full Content-Length, drop after half the bytes.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let mut req_buf = [0_u8; 2048];
            let _ = sock1.read(&mut req_buf).await.unwrap();
            let hdr1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                server_payload.len()
            );
            sock1.write_all(hdr1.as_bytes()).await.unwrap();
            sock1.write_all(&server_payload[..split_at]).await.unwrap();
            sock1.shutdown().await.unwrap();

            // Request 2: must include Range: bytes=<split_at>-, respond with 206 Partial Content.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let n2 = sock2.read(&mut req_buf).await.unwrap();
            let req2 = String::from_utf8_lossy(&req_buf[..n2]);
            assert!(
                req2.to_ascii_lowercase()
                    .contains(&format!("range: bytes={split_at}-")),
                "expected resume Range header, got: {req2}"
            );
            let rest = &server_payload[split_at..];
            let hdr2 = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {split_at}-{}/{}\r\nConnection: close\r\n\r\n",
                rest.len(),
                server_payload.len() - 1,
                server_payload.len()
            );
            sock2.write_all(hdr2.as_bytes()).await.unwrap();
            sock2.write_all(rest).await.unwrap();
            sock2.shutdown().await.unwrap();
        });

        let dir = tempfile::tempdir().unwrap();
        let inspect = HFInspectResult {
            repo_id: "org/test-resume".to_string(),
            revision_sha: "abc123".to_string(),
            last_modified: None,
            pipeline_tag: None,
            task_type: "tts".to_string(),
            recommended_driver: "kokoro".to_string(),
            supported_drivers: vec!["kokoro".to_string()],
            capabilities: json!({}),
            estimated_disk_bytes: full_payload.len() as u64,
            estimated_ram_bytes: 0,
            files_count: 1,
            security: crate::hf::inspector::HFSecurityReport {
                badge: "safe".to_string(),
                requires_trust_remote_code: false,
                has_pickle_weights: false,
                python_files: vec![],
                summary: String::new(),
            },
            compatibility: None,
            gated_repo_id: None,
            recommended_ungated_repo_id: None,
            tags: vec![],
            siblings: vec![HFSibling {
                rfilename: "model_last.pt".to_string(),
                size: full_payload.len() as u64,
                blob_id: None,
                lfs_sha256: None,
            }],
        };

        let client = reqwest::Client::builder()
            .no_proxy()
            .read_timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        let downloads = DownloadRegistry::default();
        let bus = EventBus::default();
        let endpoint = format!("http://{addr}");
        let (snap_dir, actual_size) = download_repo_snapshot(
            &client,
            &endpoint,
            &inspect,
            dir.path(),
            None,
            &[],
            &downloads,
            &bus,
            None,
            None,
        )
        .await
        .unwrap();

        server.await.unwrap();
        assert_eq!(actual_size, full_payload.len() as u64);
        assert_eq!(fs::read(snap_dir.join("model_last.pt")).unwrap(), full_payload);
    }
}
