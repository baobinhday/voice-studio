//! Shared TTS & STT inference pipelines reused by Native, OpenAI, and Voices endpoints.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value, json};
use tracing::warn;
use uuid::Uuid;

use crate::db::{ModelRow, VoiceProfileRow, VoiceSampleRow};
use crate::error::AppError;
use crate::media::{TranscriptSegment, extract_stt_wav, prepare_speech_segments, stitch_wav_files, wav_meta};
use crate::queue::JobPriority;
use crate::state::AppState;
use crate::workers::{
    AcquireRequest, DriverSpec, NotificationCallback, WorkerProcess, build_sanitized_env,
    load_driver_registry, resolve_native_binary_for_driver,
};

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
}

/// Input parameters for [`run_stt_pipeline`].
pub struct SttPipelineRequest {
    pub model_id_or_repo: Option<String>,
    pub audio_path: PathBuf,
    pub language: Option<String>,
    pub task: String,
    pub priority: JobPriority,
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

async fn resolve_voice(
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

/// Acquire a warm worker using hybrid native routing with automatic Python fallback.
pub async fn acquire_driver_worker(
    state: &AppState,
    model: &ModelRow,
    driver: &DriverSpec,
    task_type: &str,
) -> Result<Arc<WorkerProcess>, AppError> {
    if let Some(warm) = state.pool.get_loaded_worker(&model.id).await {
        return Ok(warm);
    }

    let cfg = state.settings.read().await.clone();
    let env = build_sanitized_env(&cfg);
    let model_dir_path = Path::new(&model.local_path);
    let native_bin = resolve_native_binary_for_driver(driver, Some(model_dir_path), &cfg);
    let load_config = json!({
        "hf_repo_id": model.hf_repo_id,
        "trust_remote_code": model.trust_remote_code_approved,
    });
    let device = state.hardware.preferred_device.clone();

    if let Some(bin) = native_bin {
        let pinned = task_type == "stt";
        let res = state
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
                exclusive: task_type == "music",
                estimated_ram_bytes: model.size_bytes.max(0) as u64,
                env: env.clone(),
            })
            .await;

        match res {
            Ok(worker) => return Ok(worker),
            Err(err) if driver.manifest.runtime == "hybrid" && driver.adapter_path.is_some() => {
                warn!(
                    "Native worker load failed for {} ({}): {}; falling back to Python",
                    model.hf_repo_id, driver.manifest.id, err
                );
            }
            Err(err) => return Err(err),
        }
    }

    let adapter_path = driver.adapter_path.clone().ok_or_else(|| {
        AppError::Internal(format!(
            "Driver '{}' has no compiled native binary or Python adapter.py",
            driver.manifest.id
        ))
    })?;
    let python_exe = state
        .provisioner
        .ensure_env(driver, &state.hardware, None, &cfg)
        .await?;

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
            exclusive: task_type == "music",
            estimated_ram_bytes: model.size_bytes.max(0) as u64,
            env,
        })
        .await
}

fn make_notification_callback(
    state: Arc<AppState>,
    job_id: String,
    chunk_idx: usize,
    total_chunks: usize,
    base_meta: Map<String, Value>,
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
        } else if method == "notifications/audio_chunk" {
            let mut payload = params.as_object().cloned().unwrap_or_default();
            payload.insert("job_id".to_string(), json!(job_id));
            payload.insert("chunk".to_string(), json!(chunk_idx + 1));
            payload.insert("total_chunks".to_string(), json!(total_chunks));
            state.event_bus.publish("worker.audio_chunk", Value::Object(payload));
        }
    })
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
    let (voice_profile, voice_sample, preset_id, preset_model_id) =
        resolve_voice(&state, req.voice_id_or_name.as_deref()).await?;

    let effective_model_ref = preset_model_id
        .as_deref()
        .or(req.model_id_or_repo.as_deref());
    let model = resolve_model(&state, effective_model_ref, "tts").await?;
    let driver = resolve_driver(&state, &model).await?;

    let mut extra_map = req.extra_params.as_object().cloned().unwrap_or_default();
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
    extra_map.remove("lock_default_voice");

    if let Some(pid) = preset_id {
        extra_map.entry("preset_voice_id".to_string()).or_insert(json!(pid));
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

    let segments = prepare_speech_segments(&text, 280, sentence_pause, newline_pause);
    if segments.is_empty() {
        return Err(AppError::BadRequest(
            "Input text produced no speakable segments".into(),
        ));
    }

    let speed = req.speed.clamp(0.5, 2.0);
    let lang = req
        .language
        .filter(|l| !l.trim().is_empty() && !l.eq_ignore_ascii_case("auto"));
    let ref_audio_path = voice_sample.as_ref().map(|s| s.audio_path.clone());
    let ref_text = voice_sample.as_ref().map(|s| s.transcript.clone());
    let voice_id_for_db = voice_profile.as_ref().map(|p| p.id.clone());
    let record_history = req.record_history;
    let st_for_job = state.clone();
    let model_id_for_job = model.id.clone();

    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("tts_generate", req.priority, json!({"model_id": model_id_for_job}), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_for_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let target_path = outputs_dir.join(format!("tts_{}.wav", &Uuid::new_v4().simple().to_string()[..12]));

            let mut worker = acquire_driver_worker(&st_for_job, &model, &driver, "tts")
                .await
                .map_err(|e| e.to_string())?;
            let total = segments.len();
            let mut chunk_files: Vec<(PathBuf, f64)> = Vec::with_capacity(total);

            let exec_res: Result<(u32, f64), String> = async {
                for (idx, seg) in segments.iter().enumerate() {
                    if !job_id.is_empty() && st_for_job.queue.is_cancelled(&job_id).await {
                        return Err("TTS generation cancelled".to_string());
                    }
                    let chunk_path = outputs_dir.join(format!(
                        ".chunk_{}_{}.wav",
                        &Uuid::new_v4().simple().to_string()[..10],
                        idx
                    ));
                    let mut meta = Map::new();
                    meta.insert("recycling".to_string(), json!(false));
                    let cb = make_notification_callback(
                        st_for_job.clone(),
                        job_id.clone(),
                        idx,
                        total,
                        meta,
                    );
                    let params = json!({
                        "text": seg.text,
                        "output_path": chunk_path.to_string_lossy(),
                        "voice_sample_path": ref_audio_path,
                        "reference_text": ref_text,
                        "language": lang,
                        "speed": speed,
                        "extra_params": extra_map,
                    });
                    worker
                        .call("synthesize", params, Duration::from_secs(300), Some(cb))
                        .await
                        .map_err(|e| e.to_string())?;
                    chunk_files.push((chunk_path, seg.pause_after_sec));

                    if !job_id.is_empty() {
                        st_for_job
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
                        && st_for_job
                            .pool
                            .record_chunk_and_should_recycle(&model.id, 50, 85.0, None)
                            .await
                    {
                        let _ = st_for_job.pool.unload_model(&model.id).await;
                        worker = acquire_driver_worker(&st_for_job, &model, &driver, "tts")
                            .await
                            .map_err(|e| e.to_string())?;
                    }
                }
                stitch_wav_files(&chunk_files, &target_path).map_err(|e| e.to_string())
            }
            .await;

            for (path, _) in &chunk_files {
                let _ = fs::remove_file(path);
            }
            let (sample_rate, duration_sec) = match exec_res {
                Ok(meta) => meta,
                Err(err) => {
                    let _ = fs::remove_file(&target_path);
                    return Err(err);
                }
            };

            let generation_id = if record_history {
                let params_json = serde_json::to_string(&json!({ "speed": speed })).unwrap_or_else(|_| "{}".to_string());
                let rec = st_for_job
                    .db
                    .insert_generation(
                        Some(&model.id),
                        voice_id_for_db.as_deref(),
                        &text,
                        &target_path.to_string_lossy(),
                        sample_rate,
                        duration_sec,
                        &params_json,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                Some(rec.id)
            } else {
                None
            };

            let filename = target_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("output.wav")
                .to_string();
            Ok(json!({
                "generation_id": generation_id,
                "filename": filename,
                "audio_path": target_path.to_string_lossy(),
                "audio_url": format!("/api/v1/outputs/{filename}"),
                "sample_rate": sample_rate,
                "duration_sec": duration_sec,
                "chunks_count": total,
            }))
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("TTS job channel dropped".into()))?
        .map_err(AppError::Internal)?;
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
    let job_id_slot = Arc::new(tokio::sync::RwLock::new(String::new()));
    let job_id_read = job_id_slot.clone();

    let (job_state, rx) = state
        .queue
        .submit("stt_transcribe", req.priority, json!({"model_id": model.id}), move || async move {
            let job_id = job_id_read.read().await.clone();
            let outputs_dir = st_for_job.settings.read().await.outputs_dir();
            fs::create_dir_all(&outputs_dir).map_err(|e| e.to_string())?;
            let temp_wav = outputs_dir.join(format!(".stt_16k_{}.wav", &Uuid::new_v4().simple().to_string()[..12]));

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
                let worker = acquire_driver_worker(&st_for_job, &model, &driver, "stt")
                    .await
                    .map_err(|e| e.to_string())?;
                let mut meta = Map::new();
                meta.insert("stage".to_string(), json!("transcribing"));
                meta.insert("total_sec".to_string(), json!((duration_sec * 10.0).round() / 10.0));
                let cb = make_notification_callback(st_for_job.clone(), job_id.clone(), 0, 1, meta);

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
        })
        .await;

    *job_id_slot.write().await = job_state.id.clone();

    let mut result = rx
        .await
        .map_err(|_| AppError::Internal("STT job channel dropped".into()))?
        .map_err(AppError::Internal)?;
    if let Some(obj) = result.as_object_mut() {
        obj.insert("job_id".to_string(), json!(job_state.id));
    }
    Ok(result)
}
