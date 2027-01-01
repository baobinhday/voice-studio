// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Shared TTS & STT inference pipelines reused by Native, OpenAI, and Voices endpoints.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tracing::warn;
use uuid::Uuid;

use crate::config::Settings;
use crate::db::{ModelRow, VoiceProfileRow, VoiceSampleRow};
use crate::error::AppError;
use crate::events::EventBus;
use crate::media::{
    ChunkLimits, TranscriptSegment, delivery_tag_to_instruction, extract_stt_wav,
    is_libra_tts_model, is_omnivoice_model, prepare_speech_segments_with_limits, read_wav_data,
    resolve_model_chunk_limits, resolve_model_native_inline_tags, stitch_wav_files,
    supports_delivery_instruct, wav_meta,
};
use crate::media_production::{VoiceToneDsp, apply_voice_tone_dsp};
use crate::pcm_stream::{PcmChunk, PcmStreamer};
use crate::queue::JobPriority;
use crate::state::AppState;
use crate::workers::{
    AcquireRequest, DriverSpec, ModelFormat, NativeRuntimeNeeds, NotificationCallback,
    WorkerProcess, build_sanitized_env, detect_local_model_format, is_vieneu_v3_onnx_dir,
    is_vieneu_v3_q8_dir, load_driver_registry, resolve_effective_native_binary_name,
    resolve_espeak_ng_dylib, resolve_moss_codec_dir, resolve_native_binary_for_driver,
    resolve_ort_dylib, resolve_sea_g2p_runtime,
};

const AUTO_ANCHOR_EXCLUDED_DRIVERS: &[&str] = &[
    "vieneu-tts",
    "kokoro",
    "transformers",
    "onnx-gguf",
    "zerotts",
    "supertonic",
    "orpheus-tts",
    "coqui-tts",
    "chatterbox",
    "libra-tts",
    "pocket-tts",
];

fn coerce_bool_opt(value: Option<Value>, default: bool) -> bool {
    match value {
        Some(Value::Bool(b)) => b,
        Some(Value::String(s)) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        _ => default,
    }
}

pub(crate) fn can_python_adapter_load_format(driver_id: &str, fmt: ModelFormat) -> bool {
    match fmt {
        ModelFormat::Gguf => matches!(driver_id, "vieneu-tts" | "orpheus-tts" | "onnx-gguf"),
        ModelFormat::GgmlWhisper | ModelFormat::TinyAsr => false,
        ModelFormat::Onnx => matches!(
            driver_id,
            "vieneu-tts" | "zerotts" | "supertonic" | "chatterbox-onnx" | "libra-tts" | "onnx-gguf"
        ),
        ModelFormat::CTranslate2 | ModelFormat::PyTorch | ModelFormat::Unknown => true,
    }
}

/// Input parameters for [`run_tts_pipeline`].
pub struct TtsPipelineRequest {
    pub model_id_or_repo: Option<String>,
    pub text: String,
    pub voice_id_or_name: Option<String>,
    pub speed: f32,
    pub language: Option<String>,
    pub extra_params: Value,
    pub priority: JobPriority,
    pub record_history: bool,
    /// Receives the audio while it is being generated.
    pub pcm_tx: Option<UnboundedSender<PcmChunk>>,
}

/// Input parameters for [`run_stt_pipeline`].
pub struct SttPipelineRequest {
    pub model_id_or_repo: Option<String>,
    pub audio_path: PathBuf,
    pub language: Option<String>,
    pub task: String,
    pub priority: JobPriority,
}

/// Input parameters for [`synthesize_to_wav_unlocked`].
pub struct SynthesizeWavParams {
    pub model_id_or_repo: Option<String>,
    pub text: String,
    pub voice_id_or_name: Option<String>,
    pub speed: f32,
    pub language: Option<String>,
    pub extra_params: Value,
    pub output_path: PathBuf,
    pub record_history: bool,
    pub job_id: Option<String>,
    pub report_progress: bool,
    pub voice_anchor_path: Option<PathBuf>,
    /// Receives the audio while it is being generated.
    pub pcm_tx: Option<UnboundedSender<PcmChunk>>,
}

/// Result metadata produced by [`synthesize_to_wav_unlocked`].
pub struct SynthesizeWavOutcome {
    pub generation_id: Option<String>,
    pub sample_rate: u32,
    pub duration_sec: f64,
    pub chunks_count: usize,
    pub output_path: PathBuf,
}

/// Resolve an installed model by UUID, Hugging Face repo ID, or latest model for `task_type`.
pub async fn resolve_model(
    state: &AppState,
    model_id_or_repo: Option<&str>,
    task_type: &str,
) -> Result<ModelRow, AppError> {
    if let Some(raw) = model_id_or_repo.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(by_id) = state.db.get_model(raw).await? {
            return Ok(by_id);
        }
        if let Some(by_repo) = state.db.get_model_by_repo(raw).await? {
            return Ok(by_repo);
        }
        return Err(AppError::NotFound(format!("Model '{raw}' not found")));
    }
    state
        .db
        .get_latest_model_for_task(task_type)
        .await?
        .ok_or_else(|| AppError::NotFound(format!("No installed {} model found", task_type.to_uppercase())))
}

/// Resolve driver spec for `model` from built-in drivers or imported adapters.
pub async fn resolve_driver(state: &AppState, model: &ModelRow) -> Result<DriverSpec, AppError> {
    let cfg = state.settings.read().await.clone();
    let registry = load_driver_registry(&cfg);
    registry
        .get(&model.driver_id)
        .cloned()
        .ok_or_else(|| AppError::NotFound(format!("Driver '{}' not found", model.driver_id)))
}

/// Resolve a voice reference (`default`, `preset:...`, cloned profile UUID/name, or preset row).
pub async fn resolve_voice_reference(
    state: &AppState,
    voice_id_or_name: Option<&str>,
) -> Result<(Option<VoiceProfileRow>, Option<VoiceSampleRow>, Option<String>, Option<String>), AppError> {
    let Some(raw) = voice_id_or_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok((None, None, None, None));
    };
    if raw.eq_ignore_ascii_case("default") || raw == "__default__" {
        return Ok((None, None, None, None));
    }

    if let Some(body) = raw.strip_prefix("preset:") {
        let trimmed = body.trim();
        if let Some((model_key, vid)) = trimmed.split_once(':') {
            return Ok((
                None,
                None,
                Some(vid.trim().to_string()),
                Some(model_key.trim().to_string()),
            ));
        }
        return Ok((None, None, Some(trimmed.to_string()), None));
    }

    if let Some(profile) = state.db.get_voice_profile(raw).await? {
        if profile.voice_type == "preset" {
            return Ok((
                None,
                None,
                profile.preset_voice_id.or_else(|| Some(profile.id.clone())),
                profile.source_model_id,
            ));
        }
        let samples = state.db.list_voice_samples(&profile.id).await?;
        let first_sample = samples.into_iter().next();
        return Ok((Some(profile), first_sample, None, None));
    }

    if let Some(profile) = state.db.get_cloned_voice_by_name(raw).await? {
        let samples = state.db.list_voice_samples(&profile.id).await?;
        let first_sample = samples.into_iter().next();
        return Ok((Some(profile), first_sample, None, None));
    }

    // Fallback: match against persisted preset rows by preset_voice_id or name.
    let presets = state.db.list_voice_profiles(Some("preset"), None).await?;
    if let Some(matched) = presets.into_iter().find(|p| {
        p.preset_voice_id
            .as_deref()
            .is_some_and(|pid| pid.eq_ignore_ascii_case(raw))
            || p.name.eq_ignore_ascii_case(raw)
    }) {
        return Ok((
            None,
            None,
            matched.preset_voice_id.or(Some(matched.id)),
            matched.source_model_id,
        ));
    }

    Ok((None, None, None, None))
}

/// Turn the default voice the user set for `model` into a voice reference.
///
/// Returns `None` when no default is set or the voice has no audio sample left. A saved voice is also
/// skipped when the request describes a new voice (`has_design_prompt`), since its reference
/// audio would override the description.
async fn resolve_model_default_voice(
    state: &AppState,
    model: &ModelRow,
    has_design_prompt: bool,
) -> Result<Option<(Option<VoiceProfileRow>, Option<VoiceSampleRow>, Option<String>)>, AppError> {
    let Some(voice) = model.default_voice.as_deref() else {
        return Ok(None);
    };
    if let Some(vid) = voice.strip_prefix("preset:") {
        return Ok(Some((None, None, Some(vid.to_string()))));
    }
    if has_design_prompt {
        return Ok(None);
    }
    let Some(profile) = state.db.get_voice_profile(voice).await? else {
        return Ok(None);
    };
    let sample = state.db.list_voice_samples(&profile.id).await?.into_iter().next();
    Ok(sample.map(|s| (Some(profile), Some(s), None)))
}

/// Acquire a warm worker using hybrid native routing with automatic Python fallback.
pub async fn acquire_driver_worker(
    state: &AppState,
    model: &ModelRow,
    driver: &DriverSpec,
    task_type: &str,
) -> Result<Arc<WorkerProcess>, AppError> {
    acquire_driver_worker_opts(state, model, driver, task_type, task_type == "music").await
}

struct ModelLoadingGuard {
    event_bus: EventBus,
    model_id: String,
    repo_id: String,
    task_type: String,
}

impl ModelLoadingGuard {
    fn start(
        event_bus: EventBus,
        model_id: &str,
        repo_id: &str,
        task_type: &str,
        initial_stage: &str,
    ) -> Self {
        let guard = Self {
            event_bus,
            model_id: model_id.to_string(),
            repo_id: repo_id.to_string(),
            task_type: task_type.to_string(),
        };
        guard.set_stage(initial_stage);
        guard
    }

    fn set_stage(&self, stage: &str) {
        self.event_bus.publish(
            "model.loading",
            json!({
                "model_id": self.model_id,
                "repo_id": self.repo_id,
                "task_type": self.task_type,
                "stage": stage,
                "loading": true,
            }),
        );
    }
}

impl Drop for ModelLoadingGuard {
    fn drop(&mut self) {
        self.event_bus.publish(
            "model.loading",
            json!({
                "model_id": self.model_id,
                "repo_id": self.repo_id,
                "task_type": self.task_type,
                "loading": false,
            }),
        );
    }
}

fn is_legacy_vieneu_model(driver_id: &str, hf_repo_id: &str, model_dir: &Path) -> bool {
    if !driver_id.eq_ignore_ascii_case("vieneu-tts") {
        return false;
    }
    if is_vieneu_v3_onnx_dir(model_dir) {
        return false;
    }
    let repo_low = hf_repo_id.to_ascii_lowercase();
    !(repo_low.contains("v3-turbo")
        || repo_low.contains("v3turbo")
        || repo_low.contains("v3-nano")
        || repo_low.contains("v3nano"))
}

fn find_neucodec_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    for rel in [
        "model.onnx",
        "neucodec_decoder.onnx",
        "neucodec.onnx",
        "decoder.onnx",
        "onnx/model.onnx",
        "onnx/neucodec_decoder.onnx",
        "onnx/neucodec.onnx",
        "onnx/decoder.onnx",
    ] {
        let p = dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn find_cached_neucodec_onnx(model_dir: &Path, cfg: &Settings) -> Option<PathBuf> {
    if let Some(found) = find_neucodec_in_dir(model_dir) {
        return Some(found);
    }
    if let Some(found) = find_neucodec_in_dir(&cfg.runtimes_dir().join("neucodec")) {
        return Some(found);
    }
    let hub_dir = cfg.hf_home.join("hub");
    for repo_dir in [
        "models--neuphonic--neucodec-onnx-decoder-int8",
        "models--neuphonic--neucodec-onnx-decoder",
    ] {
        let snaps = hub_dir.join(repo_dir).join("snapshots");
        if let Ok(entries) = fs::read_dir(snaps) {
            for entry in entries.flatten() {
                if let Some(found) = find_neucodec_in_dir(&entry.path()) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn resolve_hf_token(cfg: &Settings) -> Option<String> {
    if let Some(tok) = cfg.hf_token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        return Some(tok.to_string());
    }
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

async fn ensure_legacy_vieneu_neucodec(
    client: &reqwest::Client,
    model_dir: &Path,
    cfg: &Settings,
    repo_id: &str,
) -> Result<(), AppError> {
    if find_cached_neucodec_onnx(model_dir, cfg).is_some() {
        return Ok(());
    }

    let Some(token) = resolve_hf_token(cfg) else {
        return Err(AppError::BadRequest(format!(
            "VieNeu-TTS legacy/standard model '{repo_id}' requires the gated Hugging Face codec 'neuphonic/neucodec-onnx-decoder-int8'. Accept access at https://huggingface.co/neuphonic/neucodec-onnx-decoder-int8 and add your Hugging Face Token in Settings -> Storage, or install 'pnnbao-ump/VieNeu-TTS-v3-Turbo' (ungated, 48 kHz, no token required)."
        )));
    };

    let hf_base = cfg
        .hf_endpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("https://huggingface.co")
        .trim_end_matches('/');
    let url = format!("{hf_base}/neuphonic/neucodec-onnx-decoder-int8/resolve/main/model.onnx");

    let resp = match client
        .get(&url)
        .bearer_auth(&token)
        .header(reqwest::header::USER_AGENT, "voice-studio-engine")
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            warn!("Failed to fetch gated NeuCodec ONNX decoder for '{repo_id}': {err}");
            return Ok(());
        }
    };

    if matches!(
        resp.status(),
        reqwest::StatusCode::UNAUTHORIZED | reqwest::StatusCode::FORBIDDEN
    ) {
        return Err(AppError::BadRequest(format!(
            "Access denied (HTTP {}) for gated codec 'neuphonic/neucodec-onnx-decoder-int8' required by '{repo_id}'. Accept access at https://huggingface.co/neuphonic/neucodec-onnx-decoder-int8 with the account tied to your Hugging Face Token, or install 'pnnbao-ump/VieNeu-TTS-v3-Turbo' (ungated, 48 kHz).",
            resp.status().as_u16()
        )));
    }

    if !resp.status().is_success() {
        warn!(
            "Unexpected HTTP {} fetching NeuCodec ONNX decoder for '{repo_id}'",
            resp.status().as_u16()
        );
        return Ok(());
    }

    let bytes = match resp.bytes().await {
        Ok(b) if !b.is_empty() => b,
        Ok(_) => return Ok(()),
        Err(err) => {
            warn!("Failed reading NeuCodec ONNX decoder bytes for '{repo_id}': {err}");
            return Ok(());
        }
    };

    let dest_dir = cfg
        .hf_home
        .join("hub")
        .join("models--neuphonic--neucodec-onnx-decoder-int8")
        .join("snapshots")
        .join("main");
    let dest = dest_dir.join("model.onnx");
    let tmp = dest_dir.join("model.onnx.part");
    if let Err(err) = fs::create_dir_all(&dest_dir)
        .and_then(|()| fs::write(&tmp, &bytes))
        .and_then(|()| fs::rename(&tmp, &dest))
    {
        let _ = fs::remove_file(&tmp);
        warn!(
            "Failed to persist NeuCodec ONNX decoder to '{}': {err}",
            dest.display()
        );
    }
    Ok(())
}

/// Acquire a warm worker with explicit `exclusive` slot control.
pub async fn acquire_driver_worker_opts(
    state: &AppState,
    model: &ModelRow,
    driver: &DriverSpec,
    task_type: &str,
    exclusive: bool,
) -> Result<Arc<WorkerProcess>, AppError> {
    if let Some(warm) = state.pool.get_loaded_worker(&model.id).await {
        return Ok(warm);
    }

    let cfg = state.settings.read().await.clone();
    let model_dir_path = Path::new(&model.local_path);
    let local_fmt = detect_local_model_format(model_dir_path);
    let python_compatible = can_python_adapter_load_format(&driver.manifest.id, local_fmt)
        && !is_vieneu_v3_q8_dir(model_dir_path);
    let native_bin = resolve_native_binary_for_driver(driver, Some(model_dir_path), &cfg);
    let initial_stage = if native_bin.is_some()
        || state
            .provisioner
            .is_env_ready(driver, &state.hardware, Some(model_dir_path), &cfg)
    {
        "loading"
    } else {
        "provisioning"
    };
    let loading_guard = ModelLoadingGuard::start(
        state.event_bus.clone(),
        &model.id,
        &model.hf_repo_id,
        task_type,
        initial_stage,
    );
    let load_config = json!({
        "task_type": task_type,
        "hf_repo_id": model.hf_repo_id,
        "trust_remote_code": model.trust_remote_code_approved,
    });
    let device = state.hardware.preferred_device.clone();

    if is_legacy_vieneu_model(&driver.manifest.id, &model.hf_repo_id, model_dir_path) {
        ensure_legacy_vieneu_neucodec(&state.http_client, model_dir_path, &cfg, &model.hf_repo_id)
            .await?;
    }

    if let Some(bin) = native_bin {
        let needs =
            NativeRuntimeNeeds::resolve(&bin, &driver.manifest.id, &model.hf_repo_id, model_dir_path);
        let can_fallback_python =
            driver.manifest.runtime == "hybrid" && driver.adapter_path.is_some() && python_compatible;

        let mut runtime_err: Option<AppError> = None;
        if needs.ort
            && resolve_ort_dylib(&cfg).is_none()
            && let Err(err) = state
                .runtime_provisioner
                .ensure_ort_dylib(&state.http_client, &cfg, Some(&state.event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && needs.espeak
            && {
                let (lib, data) = resolve_espeak_ng_dylib(&cfg);
                lib.is_none() || (cfg!(windows) && data.is_none())
            }
            && let Err(err) = state
                .runtime_provisioner
                .ensure_espeak_ng_runtime(&state.http_client, &cfg, Some(&state.event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && needs.sea_g2p
            && {
                let (sl, sd) = resolve_sea_g2p_runtime(&cfg);
                sl.is_none() || sd.is_none()
            }
            && let Err(err) = state
                .runtime_provisioner
                .ensure_sea_g2p_runtime(&state.http_client, &cfg, Some(&state.event_bus))
                .await
        {
            runtime_err = Some(err);
        }
        if runtime_err.is_none()
            && needs.moss
            && resolve_moss_codec_dir(&cfg).is_none()
            && let Err(err) = state
                .runtime_provisioner
                .ensure_moss_codec_runtime(&state.http_client, &cfg, Some(&state.event_bus))
                .await
        {
            runtime_err = Some(err);
        }

        if let Some(err) = runtime_err {
            if can_fallback_python {
                warn!(
                    "Native runtime provisioning failed for {} ({}): {}; falling back to Python",
                    model.hf_repo_id, driver.manifest.id, err
                );
            } else {
                return Err(err);
            }
        } else {
            let env = build_sanitized_env(&cfg);
            let pinned = task_type == "stt";
            let mut res = state
                .pool
                .acquire(AcquireRequest {
                    model_id: model.id.clone(),
                    hf_repo_id: model.hf_repo_id.clone(),
                    task_type: task_type.to_string(),
                    driver_id: driver.manifest.id.clone(),
                    model_dir: model.local_path.clone(),
                    device: device.clone(),
                    python_exe: None,
                    adapter_path: None,
                    native_binary: Some(bin.clone()),
                    runtime_kind: "native".to_string(),
                    pinned,
                    config: load_config.clone(),
                    exclusive,
                    estimated_ram_bytes: model.size_bytes.max(0) as u64,
                    env,
                })
                .await;

            let ort_env_unset = std::env::var("ORT_DYLIB_PATH")
                .ok()
                .is_none_or(|v| v.trim().is_empty());
            if let Err(ref err) = res
                && needs.ort
                && ort_env_unset
                && {
                    let msg = err.to_string();
                    msg.contains("not compatible with the ONNX Runtime binary")
                        || msg.contains("dlopen failed")
                }
            {
                warn!(
                    "Cached ONNX Runtime incompatible for {} ({}): {}; refreshing ORT runtime and retrying once",
                    model.hf_repo_id, driver.manifest.id, err
                );
                if let Ok(_updated) = state
                    .runtime_provisioner
                    .refresh_ort_dylib(&state.http_client, &cfg, Some(&state.event_bus))
                    .await
                {
                    let refreshed_env = build_sanitized_env(&cfg);
                    res = state
                        .pool
                        .acquire(AcquireRequest {
                            model_id: model.id.clone(),
                            hf_repo_id: model.hf_repo_id.clone(),
                            task_type: task_type.to_string(),
                            driver_id: driver.manifest.id.clone(),
                            model_dir: model.local_path.clone(),
                            device: device.clone(),
                            python_exe: None,
                            adapter_path: None,
                            native_binary: Some(bin),
                            runtime_kind: "native".to_string(),
                            pinned,
                            config: load_config.clone(),
                            exclusive,
                            estimated_ram_bytes: model.size_bytes.max(0) as u64,
                            env: refreshed_env,
                        })
                        .await;
                }
            }

            match res {
                Ok(worker) => return Ok(worker),
                Err(err) if can_fallback_python => {
                    warn!(
                        "Native worker load failed for {} ({}): {}; falling back to Python",
                        model.hf_repo_id, driver.manifest.id, err
                    );
                }
                Err(err) => return Err(err),
            }
        }
    } else if driver.manifest.runtime == "hybrid" && !python_compatible {
        let bin_label = resolve_effective_native_binary_name(driver, Some(model_dir_path))
            .unwrap_or("native worker");
        return Err(AppError::Internal(format!(
            "Model '{}' ({local_fmt:?}) requires native worker binary '{bin_label}', which was not found",
            model.hf_repo_id
        )));
    } else if driver.manifest.id == "onnx-gguf" {
        return Err(AppError::BadRequest(format!(
            "Model '{}' uses generic GGUF/ONNX weights with no dedicated Voice Studio synthesis adapter. Please delete it and install an official PyTorch/Safetensors or curated model instead.",
            model.hf_repo_id
        )));
    } else if !python_compatible {
        return Err(AppError::BadRequest(format!(
            "Model '{}' contains {:?} weights which cannot be loaded by driver '{}'. Please delete it and install an official PyTorch/Safetensors or curated variant instead.",
            model.hf_repo_id, local_fmt, driver.manifest.id
        )));
    }

    let env = build_sanitized_env(&cfg);

    let adapter_path = driver.adapter_path.clone().ok_or_else(|| {
        AppError::Internal(format!(
            "Driver '{}' has no compiled native binary or Python adapter.py",
            driver.manifest.id
        ))
    })?;
    if !state
        .provisioner
        .is_env_ready(driver, &state.hardware, None, &cfg)
    {
        loading_guard.set_stage("provisioning");
    }
    let python_exe = state
        .provisioner
        .ensure_env(driver, &state.hardware, None, &cfg)
        .await?;
    loading_guard.set_stage("loading");

    state
        .pool
        .acquire(AcquireRequest {
            model_id: model.id.clone(),
            hf_repo_id: model.hf_repo_id.clone(),
            task_type: task_type.to_string(),
            driver_id: driver.manifest.id.clone(),
            model_dir: model.local_path.clone(),
            device,
            python_exe: Some(python_exe),
            adapter_path: Some(adapter_path),
            native_binary: None,
            runtime_kind: "python".to_string(),
            pinned: false,
            config: load_config,
            exclusive,
            estimated_ram_bytes: model.size_bytes.max(0) as u64,
            env,
        })
        .await
}

type SharedStreamer = Arc<Mutex<PcmStreamer>>;

fn lock_streamer(streamer: &SharedStreamer) -> std::sync::MutexGuard<'_, PcmStreamer> {
    streamer.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Forward a worker's inline PCM16 chunk to the client. Workers send mono audio.
fn push_worker_chunk(streamer: &SharedStreamer, params: &Value) {
    let pcm = params
        .get("pcm_b64")
        .and_then(Value::as_str)
        .and_then(|b64| BASE64.decode(b64).ok());
    let sample_rate = params
        .get("sample_rate")
        .and_then(Value::as_u64)
        .and_then(|rate| u32::try_from(rate).ok());
    if let (Some(pcm), Some(sample_rate)) = (pcm, sample_rate) {
        lock_streamer(streamer).push(&pcm, sample_rate, 1);
    }
}

fn make_notification_callback(
    state: Arc<AppState>,
    job_id: String,
    chunk_idx: usize,
    total_chunks: usize,
    base_meta: Map<String, Value>,
    live: Option<SharedStreamer>,
) -> NotificationCallback {
    let handle = tokio::runtime::Handle::current();
    Box::new(move |method: &str, params: &Value| {
        if method == "notifications/progress" {
            let sub = params
                .get("progress")
                .and_then(Value::as_f64)
                .unwrap_or(0.0)
                .clamp(0.0, 0.99);
            let overall = ((chunk_idx as f64 + sub) / total_chunks.max(1) as f64).clamp(0.0, 0.99);
            let mut meta = base_meta.clone();
            meta.insert("chunk".to_string(), json!(chunk_idx + 1));
            meta.insert("total_chunks".to_string(), json!(total_chunks));
            meta.insert("sub_progress".to_string(), json!((sub * 1000.0).round() / 1000.0));
            if let Some(stage) = params.get("stage").and_then(Value::as_str) {
                meta.insert("stage".to_string(), json!(stage));
            }
            if let Some(message) = params.get("message").and_then(Value::as_str) {
                meta.insert("message".to_string(), json!(message));
            }
            let st = state.clone();
            let jid = job_id.clone();
            handle.spawn(async move {
                st.queue.update_progress(&jid, overall, Some(Value::Object(meta))).await;
            });
        } else if method == "notifications/audio_chunk"
            && let Some(ref streamer) = live
        {
            push_worker_chunk(streamer, params);
        } else if method == "notifications/audio_chunk" {
            let mut payload = params.as_object().cloned().unwrap_or_default();
            payload.insert("job_id".to_string(), json!(job_id));
            payload.insert("chunk".to_string(), json!(chunk_idx + 1));
            payload.insert("total_chunks".to_string(), json!(total_chunks));
            state.event_bus.publish("worker.audio_chunk", Value::Object(payload));
        }
    })
}

/// Synthesize text directly to `params.output_path` without enqueueing onto `PriorityJobQueue`.
///
/// Must only be called from inside an already-queued worker closure (or single-shot pipeline)
/// to avoid deadlocking the serialized job queue.
pub async fn synthesize_to_wav_unlocked(
    state: Arc<AppState>,
    params: SynthesizeWavParams,
) -> Result<SynthesizeWavOutcome, AppError> {
    let text = params.text.trim().to_string();
    if text.is_empty() {
        return Err(AppError::BadRequest("text cannot be empty".into()));
    }
    let (mut voice_profile, mut voice_sample, mut preset_id, preset_model_id) =
        resolve_voice_reference(&state, params.voice_id_or_name.as_deref()).await?;

    let effective_model_ref = preset_model_id
        .as_deref()
        .or(params.model_id_or_repo.as_deref());
    let model = resolve_model(&state, effective_model_ref, "tts").await?;
    let driver = resolve_driver(&state, &model).await?;

    let mut extra_map = params.extra_params.as_object().cloned().unwrap_or_default();
    // Clients may send this field empty, which is not a choice of voice.
    if extra_map
        .get("preset_voice_id")
        .is_some_and(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()))
    {
        extra_map.remove("preset_voice_id");
    }
    let mut voice_anchor_path = params.voice_anchor_path;
    if voice_profile.is_none() && preset_id.is_none() && !extra_map.contains_key("preset_voice_id") {
        let has_design_prompt = extra_map
            .get("voice_design_prompt")
            .and_then(Value::as_str)
            .is_some_and(|p| !p.trim().is_empty());
        if let Some((profile, sample, preset)) =
            resolve_model_default_voice(&state, &model, has_design_prompt).await?
        {
            voice_profile = profile;
            voice_sample = sample;
            preset_id = preset;
            // The voice is now fixed, so there is no drifting timbre to anchor.
            voice_anchor_path = None;
        }
    }
    let sentence_pause = extra_map
        .remove("sentence_pause_sec")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        .clamp(0.0, 5.0);
    let newline_pause = extra_map
        .remove("newline_pause_sec")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0)
        .clamp(0.0, 5.0);
    let lock_default_voice = coerce_bool_opt(extra_map.remove("lock_default_voice"), true);
    let override_pitch = extra_map
        .remove("pitch_semitones")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let override_warmth = extra_map
        .remove("warmth_db")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let override_brightness = extra_map
        .remove("brightness_db")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);

    let base_dsp = if let Some(ref vp) = voice_profile {
        VoiceToneDsp {
            pitch_semitones: vp.pitch_semitones,
            warmth_db: vp.warmth_db,
            brightness_db: vp.brightness_db,
        }
    } else if let Some(ref pid) = preset_id {
        if let Some(pv) = state
            .db
            .get_preset_voice_profile(&model.id, pid)
            .await
            .ok()
            .flatten()
        {
            VoiceToneDsp {
                pitch_semitones: pv.pitch_semitones,
                warmth_db: pv.warmth_db,
                brightness_db: pv.brightness_db,
            }
        } else {
            VoiceToneDsp::default()
        }
    } else {
        VoiceToneDsp::default()
    };
    let effective_dsp = VoiceToneDsp {
        pitch_semitones: override_pitch.unwrap_or(base_dsp.pitch_semitones),
        warmth_db: override_warmth.unwrap_or(base_dsp.warmth_db),
        brightness_db: override_brightness.unwrap_or(base_dsp.brightness_db),
    }
    .clamped();

    let has_explicit_voice = voice_sample.is_some() || extra_map.contains_key("preset_voice_id");
    let can_auto_anchor = driver.manifest.capabilities.voice_cloning
        && !AUTO_ANCHOR_EXCLUDED_DRIVERS.contains(&driver.manifest.id.as_str());

    if let Some(pid) = preset_id {
        extra_map
            .entry("preset_voice_id".to_string())
            .or_insert(json!(pid));
    }
    if voice_sample.is_none()
        && let Some(ref vp) = voice_profile
        && let Some(ref dp) = vp.design_prompt
        && !dp.trim().is_empty()
    {
        extra_map
            .entry("voice_design_prompt".to_string())
            .or_insert(json!(dp));
    }

    let native_inline_tags = resolve_model_native_inline_tags(
        &model.hf_repo_id,
        &model.driver_id,
        &driver.manifest.capabilities.emotions,
    );
    let is_omnivoice = is_omnivoice_model(&model.hf_repo_id, &model.driver_id);
    let is_libra = is_libra_tts_model(&model.hf_repo_id, &model.driver_id);
    let is_qwen3 = model.driver_id.eq_ignore_ascii_case("qwen3-tts")
        || model.hf_repo_id.to_ascii_lowercase().contains("qwen3-tts");
    let can_instruct = supports_delivery_instruct(&model.hf_repo_id, &model.driver_id);
    let base_emotion = extra_map
        .get("emotion")
        .and_then(Value::as_str)
        .map(str::to_string);
    let base_design_prompt = extra_map
        .get("voice_design_prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let chunk_limits = resolve_model_chunk_limits(&model.hf_repo_id, &model.driver_id);
    let segments = prepare_speech_segments_with_limits(
        &text,
        &native_inline_tags,
        chunk_limits,
        sentence_pause,
        newline_pause,
    );
    if segments.is_empty() {
        return Err(AppError::BadRequest(
            "Input text produced no speakable segments".into(),
        ));
    }

    let speed = params.speed.clamp(0.5, 2.0);
    let lang = params
        .language
        .filter(|l| !l.trim().is_empty() && !l.eq_ignore_ascii_case("auto"));
    let ref_audio_path = voice_sample
        .as_ref()
        .map(|s| s.audio_path.clone())
        .or_else(|| {
            voice_anchor_path
                .as_ref()
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string())
        });
    let ref_text = voice_sample.as_ref().map(|s| s.transcript.clone());
    let voice_id_for_db = voice_profile.as_ref().map(|p| p.id.clone());

    let outputs_dir = state.settings.read().await.outputs_dir();
    if let Some(parent) = params.output_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir_all(&outputs_dir)?;

    let ephemeral_anchor_path = if lock_default_voice
        && !has_explicit_voice
        && can_auto_anchor
        && segments.len() > 1
        && ref_audio_path.is_none()
    {
        Some(outputs_dir.join(format!(".anchor_{}.wav", &Uuid::new_v4().simple().to_string()[..10])))
    } else {
        None
    };
    let mut anchor_ready = false;
    let mut anchor_ref_text: Option<String> = None;

    let job_id = params.job_id.unwrap_or_default();
    let total = segments.len();
    if params.report_progress
        && !job_id.is_empty()
        && state.pool.get_loaded_worker(&model.id).await.is_none()
    {
        let cfg = state.settings.read().await.clone();
        let stage = if state
            .provisioner
            .is_env_ready(&driver, &state.hardware, Some(Path::new(&model.local_path)), &cfg)
        {
            "loading"
        } else {
            "provisioning"
        };
        state
            .queue
            .update_progress(
                &job_id,
                0.0,
                Some(json!({
                    "stage": stage,
                    "model_id": model.id,
                    "repo_id": model.hf_repo_id,
                })),
            )
            .await;
    }
    let mut worker = acquire_driver_worker(&state, &model, &driver, "tts").await?;
    if params.report_progress && !job_id.is_empty() {
        state
            .queue
            .update_progress(
                &job_id,
                0.02,
                Some(json!({
                    "stage": "generating",
                    "chunk": 0,
                    "total_chunks": total,
                })),
            )
            .await;
    }
    let mut chunk_files: Vec<(PathBuf, f64)> = Vec::with_capacity(total);
    // Tone DSP runs on the finished file, so those voices are sent in one piece at the end.
    let live: Option<SharedStreamer> = params
        .pcm_tx
        .as_ref()
        .filter(|_| effective_dsp.is_neutral())
        .map(|tx| Arc::new(Mutex::new(PcmStreamer::new(tx.clone()))));

    let single_direct = total == 1 && segments[0].pause_after_sec == 0.0;
    let exec_res: Result<(u32, f64), AppError> = async {
        for (idx, seg) in segments.iter().enumerate() {
            if !job_id.is_empty() && state.queue.is_cancelled(&job_id).await {
                return Err(AppError::ClientClosed("TTS generation cancelled".into()));
            }
            // Stop between segments: aborting a worker call would force a model reload.
            if params.pcm_tx.as_ref().is_some_and(UnboundedSender::is_closed) {
                state.queue.cancel(&job_id).await;
                return Err(AppError::ClientClosed("TTS stream closed by client".into()));
            }
            let chunk_path = if single_direct {
                params.output_path.clone()
            } else {
                outputs_dir.join(format!(
                    ".chunk_{}_{}.wav",
                    &Uuid::new_v4().simple().to_string()[..10],
                    idx
                ))
            };
            let cb = if params.report_progress && !job_id.is_empty() {
                let mut meta = Map::new();
                meta.insert("recycling".to_string(), json!(false));
                Some(make_notification_callback(
                    state.clone(),
                    job_id.clone(),
                    idx,
                    total,
                    meta,
                    live.clone(),
                ))
            } else {
                None
            };
            let mut seg_extra_map = extra_map.clone();
            let (seg_ref_audio, seg_ref_text) = if anchor_ready
                && let Some(ref anchor_path) = ephemeral_anchor_path
            {
                seg_extra_map.remove("voice_design_prompt");
                (
                    Some(anchor_path.to_string_lossy().to_string()),
                    anchor_ref_text.clone(),
                )
            } else {
                (ref_audio_path.clone(), ref_text.clone())
            };
            if is_qwen3 && seg_ref_audio.is_some() {
                seg_extra_map.remove("voice_design_prompt");
            } else if can_instruct {
                let seg_inst = seg
                    .delivery_tag
                    .as_deref()
                    .and_then(delivery_tag_to_instruction)
                    .or_else(|| base_emotion.as_deref().and_then(delivery_tag_to_instruction));
                if let Some(inst) = seg_inst {
                    let merged = match base_design_prompt.as_deref() {
                        Some(user_prompt) => format!("{user_prompt} {inst}"),
                        None => inst.to_string(),
                    };
                    seg_extra_map.insert("voice_design_prompt".to_string(), json!(merged));
                }
            } else if is_omnivoice {
                seg_extra_map.remove("emotion");
                let wants_whisper = seg.delivery_tag.as_deref() == Some("[whispering]")
                    || base_emotion
                        .as_deref()
                        .is_some_and(|e| e.eq_ignore_ascii_case("whisper") || e.eq_ignore_ascii_case("whispering"));
                if wants_whisper {
                    let next_prompt = if seg_ref_audio.is_none()
                        && let Some(base) = base_design_prompt.as_deref()
                    {
                        if base.to_ascii_lowercase().contains("whisper") {
                            base.to_string()
                        } else {
                            format!("{base}, whisper")
                        }
                    } else {
                        "whisper".to_string()
                    };
                    seg_extra_map.insert("voice_design_prompt".to_string(), json!(next_prompt));
                }
            } else if is_libra
                && let Some(tag) = seg.delivery_tag.as_deref()
            {
                seg_extra_map.insert("delivery_tag".to_string(), json!(tag));
            }
            let rpc_params = json!({
                "text": seg.text,
                "output_path": chunk_path.to_string_lossy(),
                "voice_sample_path": seg_ref_audio,
                "reference_text": seg_ref_text,
                "language": lang,
                "speed": speed,
                "stream": live.is_some(),
                "extra_params": seg_extra_map,
            });
            let synth_res = worker
                .call("synthesize", rpc_params, Duration::from_secs(300), cb)
                .await?;
            if !chunk_path.is_file() {
                let reported_path = synth_res
                    .get("audio_path")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>");
                let chunk_name = chunk_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("chunk.wav");
                return Err(AppError::Internal(format!(
                    "worker ({}, {}) reported synthesize success for '{}' (audio_path='{}'), but chunk WAV '{}' was not created on disk",
                    model.hf_repo_id,
                    worker.runtime_kind(),
                    model.driver_id,
                    reported_path,
                    chunk_name
                )));
            }
            if let Some(ref streamer) = live {
                let mut streamer = lock_streamer(streamer);
                if !streamer.segment_has_audio() {
                    // The worker cannot stream: deliver this segment as a whole.
                    let (hdr, pcm) = read_wav_data(&chunk_path)?;
                    streamer.push(&pcm, hdr.sample_rate, hdr.channels);
                }
                streamer.end_segment(seg.pause_after_sec);
            }
            if !anchor_ready
                && let Some(ref anchor_path) = ephemeral_anchor_path
                && let Ok((_, dur)) = wav_meta(&chunk_path)
                && dur > 0.15
                && fs::copy(&chunk_path, anchor_path).is_ok()
            {
                anchor_ready = true;
                anchor_ref_text = Some(seg.text.clone());
            }
            chunk_files.push((chunk_path, seg.pause_after_sec));

            if params.report_progress && !job_id.is_empty() {
                state
                    .queue
                    .update_progress(
                        &job_id,
                        (idx + 1) as f64 / total as f64,
                        Some(json!({
                            "chunk": idx + 1,
                            "total_chunks": total,
                            "recycling": false,
                        })),
                    )
                    .await;
            }

            if idx + 1 < total
                && state
                    .pool
                    .record_chunk_and_should_recycle(&model.id, 50, 85.0, None)
                    .await
            {
                let _ = state.pool.unload_model(&model.id).await;
                worker = acquire_driver_worker(&state, &model, &driver, "tts").await?;
            }
        }
        if let Some(ref streamer) = live {
            lock_streamer(streamer).finish();
        }
        if single_direct {
            wav_meta(&params.output_path)
        } else {
            stitch_wav_files(&chunk_files, &params.output_path)
        }
    }
    .await;

    let first_chunk_for_anchor = chunk_files.first().map(|(p, _)| p.clone());
    if exec_res.is_ok()
        && voice_sample.is_none()
        && let Some(anchor_dst) = voice_anchor_path.as_ref()
        && !anchor_dst.is_file()
        && let Some(src_chunk) = first_chunk_for_anchor
    {
        let _ = fs::copy(src_chunk, anchor_dst);
    }

    if let Some(ref anchor_path) = ephemeral_anchor_path {
        let _ = fs::remove_file(anchor_path);
    }
    if !single_direct {
        for (path, _) in &chunk_files {
            let _ = fs::remove_file(path);
        }
    }
    let (sample_rate, duration_sec) = match exec_res {
        Ok(meta) => meta,
        Err(err) => {
            let _ = fs::remove_file(&params.output_path);
            return Err(err);
        }
    };
    let (sample_rate, duration_sec) = if !effective_dsp.is_neutral() {
        match apply_voice_tone_dsp(&params.output_path, effective_dsp).await {
            Ok(meta) => meta,
            Err(err) => {
                warn!("Post-TTS voice tone DSP skipped due to error: {err}");
                (sample_rate, duration_sec)
            }
        }
    } else {
        (sample_rate, duration_sec)
    };

    if let Some(tx) = params.pcm_tx.as_ref().filter(|_| live.is_none()) {
        let (hdr, data) = read_wav_data(&params.output_path)?;
        let _ = tx.send(PcmChunk {
            sample_rate: hdr.sample_rate,
            channels: hdr.channels.max(1),
            data,
        });
    }

    let generation_id = if params.record_history {
        let params_json =
            serde_json::to_string(&json!({ "speed": speed })).unwrap_or_else(|_| "{}".to_string());
        let rec = state
            .db
            .insert_generation(
                Some(&model.id),
                voice_id_for_db.as_deref(),
                &text,
                &params.output_path.to_string_lossy(),
                sample_rate,
                duration_sec,
                &params_json,
            )
            .await?;
        Some(rec.id)
    } else {
        None
    };

    Ok(SynthesizeWavOutcome {
        generation_id,
        sample_rate,
        duration_sec,
        chunks_count: total,
        output_path: params.output_path,
    })
}

/// Pre-resolved TTS model, driver, voice profile, and DSP config reused across thousands of cues.
#[derive(Debug, Clone)]
pub struct PreparedTtsTarget {
    pub model: ModelRow,
    pub driver: DriverSpec,
    pub voice_profile: Option<VoiceProfileRow>,
    pub voice_sample: Option<VoiceSampleRow>,
    pub preset_id: Option<String>,
    pub effective_dsp: VoiceToneDsp,
    pub native_inline_tags: Vec<String>,
    pub chunk_limits: ChunkLimits,
    pub can_auto_anchor: bool,
    pub has_explicit_voice: bool,
    pub is_omnivoice: bool,
    pub is_libra: bool,
    pub is_qwen3: bool,
    pub can_instruct: bool,
}

/// Resolve model, driver (from a preloaded `registry`), voice reference, and tone DSP once.
pub async fn prepare_tts_target(
    state: &AppState,
    registry: &HashMap<String, DriverSpec>,
    model_id_or_repo: Option<&str>,
    voice_id_or_name: Option<&str>,
) -> Result<PreparedTtsTarget, AppError> {
    let (mut voice_profile, mut voice_sample, mut preset_id, preset_model_id) =
        resolve_voice_reference(state, voice_id_or_name).await?;
    let effective_model_ref = preset_model_id.as_deref().or(model_id_or_repo);
    let model = resolve_model(state, effective_model_ref, "tts").await?;
    if voice_profile.is_none()
        && preset_id.is_none()
        && let Some((profile, sample, preset)) =
            resolve_model_default_voice(state, &model, false).await?
    {
        voice_profile = profile;
        voice_sample = sample;
        preset_id = preset;
    }
    let driver = registry
        .get(&model.driver_id)
        .cloned()
        .ok_or_else(|| AppError::NotFound(format!("Driver '{}' not found", model.driver_id)))?;

    let effective_dsp = if let Some(ref vp) = voice_profile {
        VoiceToneDsp {
            pitch_semitones: vp.pitch_semitones,
            warmth_db: vp.warmth_db,
            brightness_db: vp.brightness_db,
        }
    } else if let Some(ref pid) = preset_id {
        if let Some(pv) = state
            .db
            .get_preset_voice_profile(&model.id, pid)
            .await
            .ok()
            .flatten()
        {
            VoiceToneDsp {
                pitch_semitones: pv.pitch_semitones,
                warmth_db: pv.warmth_db,
                brightness_db: pv.brightness_db,
            }
        } else {
            VoiceToneDsp::default()
        }
    } else {
        VoiceToneDsp::default()
    }
    .clamped();

    let has_explicit_voice = voice_sample.is_some() || preset_id.is_some();
    let can_auto_anchor = driver.manifest.capabilities.voice_cloning
        && !AUTO_ANCHOR_EXCLUDED_DRIVERS.contains(&driver.manifest.id.as_str());
    let native_inline_tags = resolve_model_native_inline_tags(
        &model.hf_repo_id,
        &model.driver_id,
        &driver.manifest.capabilities.emotions,
    );
    let chunk_limits = resolve_model_chunk_limits(&model.hf_repo_id, &model.driver_id);

    Ok(PreparedTtsTarget {
        is_omnivoice: is_omnivoice_model(&model.hf_repo_id, &model.driver_id),
        is_libra: is_libra_tts_model(&model.hf_repo_id, &model.driver_id),
        is_qwen3: model.driver_id.eq_ignore_ascii_case("qwen3-tts")
            || model.hf_repo_id.to_ascii_lowercase().contains("qwen3-tts"),
        can_instruct: supports_delivery_instruct(&model.hf_repo_id, &model.driver_id),
        model,
        driver,
        voice_profile,
        voice_sample,
        preset_id,
        effective_dsp,
        native_inline_tags,
        chunk_limits,
        can_auto_anchor,
        has_explicit_voice,
    })
}

/// Spawn a standalone extra TTS worker outside [`ModelPool`] with capped thread counts.
///
/// The caller owns the returned worker and MUST call `worker.terminate().await` when done.
pub async fn spawn_ephemeral_tts_worker(
    state: &AppState,
    model: &ModelRow,
    driver: &DriverSpec,
    intra_threads: usize,
) -> Result<Arc<WorkerProcess>, AppError> {
    let cfg = state.settings.read().await.clone();
    let model_dir_path = Path::new(&model.local_path);
    let local_fmt = detect_local_model_format(model_dir_path);
    let python_compatible = can_python_adapter_load_format(&driver.manifest.id, local_fmt)
        && !is_vieneu_v3_q8_dir(model_dir_path);
    let native_bin = resolve_native_binary_for_driver(driver, Some(model_dir_path), &cfg);
    let load_config = json!({
        "task_type": "tts",
        "hf_repo_id": model.hf_repo_id,
        "trust_remote_code": model.trust_remote_code_approved,
    });
    let device = state.hardware.preferred_device.clone();

    let mut env = build_sanitized_env(&cfg);
    let threads_str = intra_threads.max(1).to_string();
    env.insert("VOICE_STUDIO_INTRA_THREADS".to_string(), threads_str.clone());
    env.insert("OMP_NUM_THREADS".to_string(), threads_str.clone());
    env.insert("ORT_NUM_THREADS".to_string(), threads_str.clone());
    // The VieNeu q8 worker takes its thread count from here.
    env.insert("RAYON_NUM_THREADS".to_string(), threads_str);

    let worker = if let Some(bin) = native_bin {
        Arc::new(WorkerProcess::native(bin, env))
    } else if python_compatible && let Some(adapter_path) = driver.adapter_path.clone() {
        if !state
            .provisioner
            .is_env_ready(driver, &state.hardware, None, &cfg)
        {
            return Err(AppError::BadRequest(
                "Driver Python environment not ready for parallel helper worker".into(),
            ));
        }
        let python_exe = state
            .provisioner
            .ensure_env(driver, &state.hardware, None, &cfg)
            .await?;
        Arc::new(WorkerProcess::python(python_exe, adapter_path, env))
    } else {
        return Err(AppError::Internal(
            "No compatible runtime available for ephemeral TTS worker".into(),
        ));
    };

    worker.start().await?;
    if let Err(err) = worker
        .call(
            "load",
            json!({
                "model_dir": model.local_path,
                "device": device,
                "config": load_config,
            }),
            Duration::from_secs(180),
            None,
        )
        .await
    {
        worker.terminate().await;
        return Err(err);
    }
    Ok(worker)
}

/// Synthesize text directly through a pre-resolved [`PreparedTtsTarget`] and warm [`WorkerProcess`].
///
/// Zero SQLite queries and zero `manifest.yaml` scans per cue.
#[allow(clippy::too_many_arguments)]
pub async fn synthesize_prepared_to_wav(
    target: &PreparedTtsTarget,
    worker: &Arc<WorkerProcess>,
    text: &str,
    speed: f32,
    language: Option<&str>,
    output_path: &Path,
    outputs_dir: &Path,
    voice_anchor_path: Option<&Path>,
) -> Result<(u32, f64), AppError> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(AppError::BadRequest("text cannot be empty".into()));
    }
    let segments = prepare_speech_segments_with_limits(
        trimmed,
        &target.native_inline_tags,
        target.chunk_limits,
        0.0,
        0.0,
    );
    if segments.is_empty() {
        return Err(AppError::BadRequest(
            "Input text produced no speakable segments".into(),
        ));
    }

    let mut base_extra = Map::new();
    if let Some(ref pid) = target.preset_id {
        base_extra.insert("preset_voice_id".to_string(), json!(pid));
    }
    if target.voice_sample.is_none()
        && let Some(ref vp) = target.voice_profile
        && let Some(ref dp) = vp.design_prompt
        && !dp.trim().is_empty()
    {
        base_extra.insert("voice_design_prompt".to_string(), json!(dp));
    }
    let base_design_prompt = base_extra
        .get("voice_design_prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let ref_audio_path = target
        .voice_sample
        .as_ref()
        .map(|s| s.audio_path.clone())
        .or_else(|| {
            voice_anchor_path
                .filter(|p| p.is_file())
                .map(|p| p.to_string_lossy().to_string())
        });
    let ref_text = target.voice_sample.as_ref().map(|s| s.transcript.clone());
    let speed = speed.clamp(0.5, 2.0);
    let lang = language.filter(|l| !l.trim().is_empty() && !l.eq_ignore_ascii_case("auto"));

    let total = segments.len();
    let single_direct = total == 1 && segments[0].pause_after_sec == 0.0;
    let mut chunk_files: Vec<(PathBuf, f64)> = Vec::with_capacity(total);

    let exec_res: Result<(u32, f64), AppError> = async {
        for (idx, seg) in segments.iter().enumerate() {
            let chunk_path = if single_direct {
                output_path.to_path_buf()
            } else {
                outputs_dir.join(format!(
                    ".chunk_{}_{}.wav",
                    &Uuid::new_v4().simple().to_string()[..10],
                    idx
                ))
            };
            let mut seg_extra = base_extra.clone();
            if target.is_qwen3 && ref_audio_path.is_some() {
                seg_extra.remove("voice_design_prompt");
            } else if target.can_instruct {
                if let Some(inst) = seg
                    .delivery_tag
                    .as_deref()
                    .and_then(delivery_tag_to_instruction)
                {
                    let merged = match base_design_prompt.as_deref() {
                        Some(up) => format!("{up} {inst}"),
                        None => inst.to_string(),
                    };
                    seg_extra.insert("voice_design_prompt".to_string(), json!(merged));
                }
            } else if target.is_omnivoice {
                seg_extra.remove("emotion");
                if seg.delivery_tag.as_deref() == Some("[whispering]") {
                    let next_prompt = if ref_audio_path.is_none()
                        && let Some(base) = base_design_prompt.as_deref()
                    {
                        if base.to_ascii_lowercase().contains("whisper") {
                            base.to_string()
                        } else {
                            format!("{base}, whisper")
                        }
                    } else {
                        "whisper".to_string()
                    };
                    seg_extra.insert("voice_design_prompt".to_string(), json!(next_prompt));
                }
            } else if target.is_libra
                && let Some(tag) = seg.delivery_tag.as_deref()
            {
                seg_extra.insert("delivery_tag".to_string(), json!(tag));
            }

            let rpc_params = json!({
                "text": seg.text,
                "output_path": chunk_path.to_string_lossy(),
                "voice_sample_path": ref_audio_path,
                "reference_text": ref_text,
                "language": lang,
                "speed": speed,
                "extra_params": seg_extra,
            });
            let synth_res = worker
                .call("synthesize", rpc_params, Duration::from_secs(300), None)
                .await?;
            if !chunk_path.is_file() {
                let reported = synth_res
                    .get("audio_path")
                    .and_then(Value::as_str)
                    .unwrap_or("<missing>");
                return Err(AppError::Internal(format!(
                    "worker ({}, {}) did not produce WAV '{}', reported '{reported}'",
                    target.model.hf_repo_id,
                    worker.runtime_kind(),
                    chunk_path.display()
                )));
            }
            chunk_files.push((chunk_path, seg.pause_after_sec));
        }

        if single_direct {
            wav_meta(output_path)
        } else {
            stitch_wav_files(&chunk_files, output_path)
        }
    }
    .await;

    let first_chunk = chunk_files.first().map(|(p, _)| p.clone());
    if exec_res.is_ok()
        && target.voice_sample.is_none()
        && let Some(anchor_dst) = voice_anchor_path
        && !anchor_dst.is_file()
        && let Some(src_chunk) = first_chunk
    {
        let _ = fs::copy(src_chunk, anchor_dst);
    }

    if !single_direct {
        for (path, _) in &chunk_files {
            let _ = fs::remove_file(path);
        }
    }

    let (sr, dur) = match exec_res {
        Ok(meta) => meta,
        Err(err) => {
            let _ = fs::remove_file(output_path);
            return Err(err);
        }
    };

    if !target.effective_dsp.is_neutral() {
        match apply_voice_tone_dsp(output_path, target.effective_dsp).await {
            Ok(meta) => Ok(meta),
            Err(err) => {
                warn!("Post-TTS voice tone DSP skipped due to error: {err}");
                Ok((sr, dur))
            }
        }
    } else {
        Ok((sr, dur))
    }
}

fn map_queue_err(err: String) -> AppError {
    if err.eq_ignore_ascii_case("cancelled") || err.to_ascii_lowercase().contains("cancelled") {
        AppError::ClientClosed(err)
    } else {
        AppError::Internal(err)
    }
}

/// Queue and execute a TTS synthesis pipeline through the PriorityJobQueue.
pub async fn run_tts_pipeline(
    state: Arc<AppState>,
    req: TtsPipelineRequest,
) -> Result<Value, AppError> {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return Err(AppError::BadRequest("text cannot be empty".into()));
    }
    let (_, _, _, preset_model_id) =
        resolve_voice_reference(&state, req.voice_id_or_name.as_deref()).await?;
    let effective_model_ref = preset_model_id
        .as_deref()
        .or(req.model_id_or_repo.as_deref());
    let model = resolve_model(&state, effective_model_ref, "tts").await?;
    let model_id_for_job = model.id.clone();
    let repo_id_for_job = model.hf_repo_id.clone();

    let st_for_job = state.clone();

    let (job_state, rx) = state
        .queue
        .submit_with_id(
            "tts_generate",
            req.priority,
            json!({ "model_id": model_id_for_job, "repo_id": repo_id_for_job }),
            move |job_id| async move {
                let outputs_dir = st_for_job.settings.read().await.outputs_dir();
                fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
                let target_path = outputs_dir.join(format!(
                    "tts_{}.wav",
                    &Uuid::new_v4().simple().to_string()[..12]
                ));

                let outcome = synthesize_to_wav_unlocked(
                    st_for_job,
                    SynthesizeWavParams {
                        model_id_or_repo: req.model_id_or_repo,
                        text,
                        voice_id_or_name: req.voice_id_or_name,
                        speed: req.speed,
                        language: req.language,
                        extra_params: req.extra_params,
                        output_path: target_path,
                        record_history: req.record_history,
                        job_id: Some(job_id),
                        report_progress: true,
                        voice_anchor_path: None,
                        pcm_tx: req.pcm_tx,
                    },
                )
                .await
                .map_err(|e| e.to_string())?;

                let filename = outcome
                    .output_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("output.wav")
                    .to_string();
                Ok(json!({
                    "generation_id": outcome.generation_id,
                    "filename": filename,
                    "audio_path": outcome.output_path.to_string_lossy(),
                    "audio_url": format!("/api/v1/outputs/{filename}"),
                    "sample_rate": outcome.sample_rate,
                    "duration_sec": outcome.duration_sec,
                    "chunks_count": outcome.chunks_count,
                }))
            },
        )
        .await;

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("TTS job channel dropped".into()))?
        .map_err(map_queue_err)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

/// Queue and execute an STT transcription pipeline through the PriorityJobQueue.
pub async fn run_stt_pipeline(
    state: Arc<AppState>,
    req: SttPipelineRequest,
) -> Result<Value, AppError> {
    let model = resolve_model(&state, req.model_id_or_repo.as_deref(), "stt").await?;
    let driver = resolve_driver(&state, &model).await?;

    let st_for_job = state.clone();

    let (job_state, rx) = state
        .queue
        .submit_with_id(
            "stt_transcribe",
            req.priority,
            json!({ "model_id": model.id, "repo_id": model.hf_repo_id }),
            move |job_id| async move {
                let outputs_dir = st_for_job.settings.read().await.outputs_dir();
                fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
                let temp_wav = outputs_dir.join(format!(
                    ".stt_16k_{}.wav",
                    &Uuid::new_v4().simple().to_string()[..12]
                ));

                if !job_id.is_empty() {
                    st_for_job
                        .queue
                        .update_progress(&job_id, 0.02, Some(json!({"stage": "extracting"})))
                        .await;
                }
                let (prepared_wav, owns_temp) = extract_stt_wav(&req.audio_path, &temp_wav)
                    .await
                    .map_err(|e| e.to_string())?;

                let duration_sec = wav_meta(&prepared_wav).map(|(_, d)| d).unwrap_or(0.0);
                let res: Result<Value, String> = async {
                    if !job_id.is_empty()
                        && st_for_job.pool.get_loaded_worker(&model.id).await.is_none()
                    {
                        let cfg = st_for_job.settings.read().await.clone();
                        let stage = if st_for_job
                            .provisioner
                            .is_env_ready(
                                &driver,
                                &st_for_job.hardware,
                                Some(Path::new(&model.local_path)),
                                &cfg,
                            )
                        {
                            "loading"
                        } else {
                            "provisioning"
                        };
                        st_for_job
                            .queue
                            .update_progress(
                                &job_id,
                                0.03,
                                Some(json!({
                                    "stage": stage,
                                    "model_id": model.id,
                                    "repo_id": model.hf_repo_id,
                                })),
                            )
                            .await;
                    }
                    let worker = acquire_driver_worker(&st_for_job, &model, &driver, "stt")
                        .await
                        .map_err(|e| e.to_string())?;
                    if !job_id.is_empty() {
                        st_for_job
                            .queue
                            .update_progress(
                                &job_id,
                                0.05,
                                Some(json!({
                                    "stage": "transcribing",
                                    "total_sec": (duration_sec * 10.0).round() / 10.0,
                                })),
                            )
                            .await;
                    }
                    let mut meta = Map::new();
                    meta.insert("stage".to_string(), json!("transcribing"));
                    meta.insert("total_sec".to_string(), json!((duration_sec * 10.0).round() / 10.0));
                    let cb =
                        make_notification_callback(st_for_job.clone(), job_id.clone(), 0, 1, meta, None);

                let raw = worker
                    .call(
                        "transcribe",
                        json!({
                            "audio_path": prepared_wav.to_string_lossy(),
                            "language": req.language,
                            "task": req.task,
                        }),
                        Duration::from_secs(300),
                        Some(cb),
                    )
                    .await
                    .map_err(|e| e.to_string())?;

                let text = raw
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let language = raw
                    .get("language")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or(req.language);
                let mut segments: Vec<TranscriptSegment> = raw
                    .get("segments")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|item| {
                        let seg_text = item.get("text")?.as_str()?.trim().to_string();
                        if seg_text.is_empty() {
                            return None;
                        }
                        Some(TranscriptSegment {
                            start: item.get("start").and_then(Value::as_f64).unwrap_or(0.0),
                            end: item.get("end").and_then(Value::as_f64).unwrap_or(0.0),
                            text: seg_text,
                        })
                    })
                    .collect();
                if segments.is_empty() && !text.is_empty() {
                    segments.push(TranscriptSegment {
                        start: 0.0,
                        end: if duration_sec > 0.0 { duration_sec } else { 5.0 },
                        text: text.clone(),
                    });
                }

                Ok(json!({
                    "text": text,
                    "language": language,
                    "segments": segments,
                    "duration_sec": (duration_sec * 100.0).round() / 100.0,
                    "chunks_count": 1,
                }))
            }
            .await;

            if owns_temp {
                let _ = fs::remove_file(&prepared_wav);
            }
            res
            },
        )
        .await;

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("STT job channel dropped".into()))?
        .map_err(map_queue_err)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_adapter_format_guard_blocks_incompatible_native_only_formats() {
        assert!(!can_python_adapter_load_format("kokoro", ModelFormat::Onnx));
        assert!(!can_python_adapter_load_format(
            "faster-whisper",
            ModelFormat::GgmlWhisper
        ));
        assert!(can_python_adapter_load_format("kokoro", ModelFormat::PyTorch));
        assert!(can_python_adapter_load_format("zerotts", ModelFormat::Onnx));
        assert!(can_python_adapter_load_format(
            "vieneu-tts",
            ModelFormat::Gguf
        ));
        assert!(!can_python_adapter_load_format("qwen3-tts", ModelFormat::Gguf));
        assert!(!can_python_adapter_load_format("qwen3-tts", ModelFormat::Onnx));
        assert!(can_python_adapter_load_format(
            "orpheus-tts",
            ModelFormat::Gguf
        ));
        assert!(can_python_adapter_load_format(
            "libra-tts",
            ModelFormat::Onnx
        ));
    }

    #[test]
    fn legacy_vieneu_detection_and_int8_neucodec_cache_lookup() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("model");
        fs::create_dir_all(&model_dir).unwrap();

        assert!(is_legacy_vieneu_model(
            "vieneu-tts",
            "pnnbao-ump/VieNeu-TTS-0.3B-q4-gguf",
            &model_dir
        ));
        assert!(is_legacy_vieneu_model(
            "vieneu-tts",
            "pnnbao-ump/VieNeu-TTS",
            &model_dir
        ));
        assert!(!is_legacy_vieneu_model(
            "vieneu-tts",
            "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            &model_dir
        ));
        assert!(!is_legacy_vieneu_model(
            "kokoro",
            "onnx-community/Kokoro-82M-v1.0-ONNX",
            &model_dir
        ));

        let hf_home = tmp.path().join("hf");
        let cfg = Settings::for_dirs(tmp.path().join("data"), hf_home.clone());
        assert!(find_cached_neucodec_onnx(&model_dir, &cfg).is_none());

        let int8_dir = hf_home
            .join("hub")
            .join("models--neuphonic--neucodec-onnx-decoder-int8")
            .join("snapshots")
            .join("main");
        fs::create_dir_all(&int8_dir).unwrap();
        let int8_file = int8_dir.join("model.onnx");
        fs::write(&int8_file, b"onnx").unwrap();
        assert_eq!(find_cached_neucodec_onnx(&model_dir, &cfg), Some(int8_file));
    }
}
