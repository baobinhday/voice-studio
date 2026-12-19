//! Native `whisper.cpp` STT engine wrapper using `whisper-rs`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::thread;

use native_worker_rpc::{
    NotificationSender, ProgressNotification, TranscriptionRequest, TranscriptionResult,
    TranscriptionSegment, WorkerError, audio,
};
use serde_json::Value;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, get_lang_str,
};

const WHISPER_SAMPLE_RATE: u32 = 16_000;
const GGML_MAGIC_HEADERS: &[[u8; 4]] = &[
    *b"lmgg",
    *b"ggml",
    *b"ggjt",
    *b"ggmf",
    *b"ggla",
];
const MAX_SCAN_DEPTH: usize = 3;

/// Return `true` when `path` starts with a known GGML magic header.
fn has_ggml_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut header = [0_u8; 4];
    file.read_exact(&mut header).is_ok() && GGML_MAGIC_HEADERS.contains(&header)
}

fn collect_ggml_candidates(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth < MAX_SCAN_DEPTH {
                collect_ggml_candidates(&path, depth + 1, out);
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let is_bin = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"));
        if is_bin && has_ggml_magic(&path) {
            out.push(path);
        }
    }
}

/// Locate a valid GGML Whisper `.bin` model file from a direct path or model directory.
///
/// Rejects non-GGML `.bin` files (such as CTranslate2 `model.bin`) so `whisper.cpp`
/// never attempts to parse incompatible weight formats.
pub fn find_ggml_model_file(model_dir: &Path) -> Result<PathBuf, WorkerError> {
    if model_dir.is_file() {
        if has_ggml_magic(model_dir) {
            return Ok(model_dir.to_path_buf());
        }
        return Err(WorkerError::Runtime(format!(
            "file is not a valid GGML whisper model: {}",
            model_dir.display()
        )));
    }

    if !model_dir.is_dir() {
        return Err(WorkerError::Runtime(format!(
            "model path does not exist: {}",
            model_dir.display()
        )));
    }

    let mut candidates = Vec::new();
    collect_ggml_candidates(model_dir, 0, &mut candidates);
    candidates.sort_by(|a, b| {
        let a_is_ggml = a
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().starts_with("ggml-"));
        let b_is_ggml = b
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().starts_with("ggml-"));
        b_is_ggml.cmp(&a_is_ggml).then_with(|| a.cmp(b))
    });

    candidates.into_iter().next().ok_or_else(|| {
        WorkerError::Runtime(format!(
            "no GGML whisper model (.bin) found in {}",
            model_dir.display()
        ))
    })
}

/// Resample mono `f32` audio to 16 kHz for `whisper.cpp`.
///
/// Uses box-average smoothing around each source index when downsampling to reduce aliasing,
/// and linear interpolation when upsampling.
#[must_use]
pub fn resample_to_16k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || src_sr == WHISPER_SAMPLE_RATE {
        return samples.to_vec();
    }

    let ratio = f64::from(src_sr) / f64::from(WHISPER_SAMPLE_RATE);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let last_idx = samples.len() - 1;
    let mut output = Vec::with_capacity(out_len);

    if src_sr > WHISPER_SAMPLE_RATE {
        let half_window = (ratio * 0.5).ceil() as usize;
        for out_i in 0..out_len {
            let center = (out_i as f64) * ratio;
            let base = center.round() as isize;
            let start = base.saturating_sub(half_window as isize).max(0) as usize;
            let end = (base + half_window as isize).min(last_idx as isize) as usize;
            let mut sum = 0.0_f32;
            let mut count = 0_usize;
            for &sample in &samples[start..=end] {
                sum += sample;
                count += 1;
            }
            output.push(if count > 0 { sum / count as f32 } else { 0.0 });
        }
        return output;
    }

    for out_i in 0..out_len {
        let src_pos = (out_i as f64) * ratio;
        let idx = src_pos.floor() as usize;
        if idx >= last_idx {
            output.push(samples[last_idx]);
        } else {
            let frac = (src_pos - idx as f64) as f32;
            let a = samples[idx];
            let b = samples[idx + 1];
            output.push(a + (b - a) * frac);
        }
    }
    output
}

/// Convert `whisper.cpp` centisecond timestamps (`10ms` ticks) to seconds.
#[must_use]
pub fn centiseconds_to_seconds(cs: i64) -> f64 {
    (cs.max(0) as f64) / 100.0
}

/// Loaded `whisper.cpp` context ready for transcription requests.
pub struct WhisperEngine {
    ctx: WhisperContext,
}

impl WhisperEngine {
    /// Load a GGML Whisper model from `model_dir` with optional GPU acceleration.
    pub fn load(
        model_dir: &Path,
        device: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<Self, WorkerError> {
        let model_path = find_ggml_model_file(model_dir)?;
        let path_str = model_path
            .to_str()
            .ok_or_else(|| WorkerError::Runtime("non-UTF-8 model path".into()))?;

        let mut ctx_params = WhisperContextParameters::default();
        ctx_params.use_gpu(!device.eq_ignore_ascii_case("cpu"));
        if let Some(flash_attn) = config.get("flash_attn").and_then(Value::as_bool) {
            ctx_params.flash_attn(flash_attn);
        }

        let ctx = WhisperContext::new_with_params(path_str, ctx_params)
            .map_err(|err| WorkerError::Runtime(format!("whisper init failed: {err}")))?;
        Ok(Self { ctx })
    }

    /// Transcribe (or translate to English) the WAV file referenced in `req`.
    pub fn transcribe(
        &self,
        req: &TranscriptionRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<TranscriptionResult, WorkerError> {
        let (samples, sample_rate) = audio::read_wav_mono_f32(Path::new(&req.audio_path))?;
        if samples.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: req.language.clone(),
                segments: Vec::new(),
            });
        }

        let audio_16k = resample_to_16k(&samples, sample_rate);
        notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "transcribing".into(),
            progress: 0.1,
            message: Some("running whisper inference".into()),
        })?;

        let mut state = self
            .ctx
            .create_state()
            .map_err(|err| WorkerError::Runtime(format!("whisper create_state failed: {err}")))?;

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        let default_threads = thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8) as i32)
            .unwrap_or(4);
        let n_threads = req
            .extra_params
            .get("n_threads")
            .and_then(Value::as_i64)
            .map(|v| v.clamp(1, 32) as i32)
            .unwrap_or(default_threads);
        params.set_n_threads(n_threads);

        let normalized_lang = req
            .language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));
        params.set_language(normalized_lang);
        params.set_translate(req.task.eq_ignore_ascii_case("translate"));

        if let Some(prompt) = req
            .extra_params
            .get("initial_prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            params.set_initial_prompt(prompt);
        }

        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        state
            .full(params, &audio_16k)
            .map_err(|err| WorkerError::Runtime(format!("whisper inference failed: {err}")))?;

        let mut segments = Vec::new();
        let mut texts = Vec::new();
        for segment in state.as_iter() {
            let raw_text = segment
                .to_str_lossy()
                .map_err(|err| WorkerError::Runtime(format!("whisper segment text failed: {err}")))?;
            let trimmed = raw_text.trim();
            if trimmed.is_empty() {
                continue;
            }
            segments.push(TranscriptionSegment {
                start: centiseconds_to_seconds(segment.start_timestamp()),
                end: centiseconds_to_seconds(segment.end_timestamp()),
                text: trimmed.to_string(),
            });
            texts.push(trimmed.to_string());
        }

        let detected_lang = get_lang_str(state.full_lang_id_from_state())
            .map(str::to_string)
            .or_else(|| normalized_lang.map(str::to_string));

        notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "transcribing".into(),
            progress: 0.95,
            message: Some("formatting segments".into()),
        })?;

        Ok(TranscriptionResult {
            text: texts.join(" ").trim().to_string(),
            language: detected_lang,
            segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_whisper_{label}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn find_ggml_model_file_detects_magic_and_rejects_ctranslate2() {
        let dir = make_temp_dir("magic");
        let ct2_file = dir.join("model.bin");
        fs::write(&ct2_file, b"\x00\x01\x02\x03rest").unwrap();

        let err = find_ggml_model_file(&dir).unwrap_err();
        assert!(err.to_string().contains("no GGML whisper model"));
        assert!(find_ggml_model_file(&ct2_file).is_err());

        let custom_ggml = dir.join("custom.bin");
        fs::write(&custom_ggml, b"lmgg\x00\x00\x00\x00").unwrap();
        assert_eq!(find_ggml_model_file(&dir).unwrap(), custom_ggml);

        let preferred_ggml = dir.join("ggml-tiny.bin");
        fs::write(&preferred_ggml, b"lmgg\x00\x00\x00\x00").unwrap();
        assert_eq!(find_ggml_model_file(&dir).unwrap(), preferred_ggml);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resample_to_16k_passthrough_and_downsample() {
        let src_16k: Vec<f32> = (0..160).map(|i| (i as f32) * 0.001).collect();
        assert_eq!(resample_to_16k(&src_16k, 16_000), src_16k);

        let src_48k: Vec<f32> = (0..4800)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.5)
            .collect();
        let down = resample_to_16k(&src_48k, 48_000);
        let diff = (down.len() as isize - 1600).abs();
        assert!(diff <= 1, "expected ~1600 samples, got {}", down.len());
        assert!(down.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn centiseconds_to_seconds_clamps_negative_and_scales() {
        assert_eq!(centiseconds_to_seconds(-5), 0.0);
        assert_eq!(centiseconds_to_seconds(0), 0.0);
        assert!((centiseconds_to_seconds(125) - 1.25).abs() < f64::EPSILON);
    }
}
