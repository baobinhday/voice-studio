//! Native pure-Rust `tinyasr` STT engine wrapper supporting gzipped `.tzf.gz` packs,
//! Silero VAD, `tinylid` automatic language detection, and `tinypar` paragraphing.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;

use flate2::read::GzDecoder;
use native_worker_rpc::{
    NotificationSender, ProgressNotification, TranscriptionRequest, TranscriptionResult,
    TranscriptionSegment, WorkerError, audio,
};
use serde_json::Value;
use tinyasr::{DEFAULT_BEAM, DEFAULT_CONTEXT_SCORE, Files, Models, SAMPLE_RATE, Transcription, Word};

const MAX_SCAN_DEPTH: usize = 3;
const MAX_CACHED_PACKS: usize = 2;
const CHUNK_SAMPLES: usize = SAMPLE_RATE as usize; // 1 second per push

const MIN_SAMPLE_RATE: u32 = 1_000;
/// Far above the published packs, which unpack to tens of megabytes.
const MAX_UNPACKED_BYTES: u64 = 1 << 30;

/// Read a file, transparently decompressing gzipped payloads (`.gz` suffix or magic bytes).
pub fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>, WorkerError> {
    let raw = fs::read(path)
        .map_err(|e| WorkerError::Runtime(format!("failed to read {}: {e}", path.display())))?;
    let is_gzip = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
        || (raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b);
    if !is_gzip {
        return Ok(raw);
    }
    let mut decoder = GzDecoder::new(raw.as_slice()).take(MAX_UNPACKED_BYTES + 1);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| {
        WorkerError::Runtime(format!("failed to decompress {}: {e}", path.display()))
    })?;
    if out.len() as u64 > MAX_UNPACKED_BYTES {
        return Err(WorkerError::Runtime(format!("{} is too large once unpacked", path.display())));
    }
    Ok(out)
}

/// Normalize user-supplied language codes and common regional/alias tags.
#[must_use]
pub fn normalize_language_code(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase().replace('_', "-");
    match lower.as_str() {
        "zh-cn" | "zh-tw" | "zh-hk" | "zh-hans" | "zh-hant" | "cmn" => "zh".to_string(),
        "nb" | "nn" | "no-bokmal" | "no-nynorsk" => "no".to_string(),
        "iw" | "he-il" => "he".to_string(),
        "fil" => "tl".to_string(),
        other => other.split('-').next().unwrap_or(other).to_string(),
    }
}

/// Parse language codes encoded in a `.tzf` / `.tzf.gz` pack filename (e.g. `en-es-it-pt.tzf.gz`).
#[must_use]
pub fn parse_pack_languages(path: &Path) -> Vec<String> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let lower = name.to_ascii_lowercase();
    let stem = lower
        .strip_suffix(".tzf.gz")
        .or_else(|| lower.strip_suffix(".tzf"))
        .unwrap_or("");
    if stem.is_empty() {
        return Vec::new();
    }
    stem.split('-')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

fn pack_priority(path: &Path) -> u8 {
    let lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if lower.starts_with("en-es-it-pt.") {
        0
    } else if lower.starts_with("en-ru-uk.") {
        1
    } else {
        2
    }
}

fn collect_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            if depth < MAX_SCAN_DEPTH {
                collect_files(&p, depth + 1, out);
            }
        } else if p.is_file() {
            out.push(p);
        }
    }
}

struct DiscoveredAssets {
    vad_path: PathBuf,
    lid_path: Option<PathBuf>,
    para_path: Option<PathBuf>,
    lang_to_pack: BTreeMap<String, PathBuf>,
}

fn discover_assets(model_dir: &Path) -> Result<DiscoveredAssets, WorkerError> {
    if !model_dir.is_dir() {
        return Err(WorkerError::Runtime(format!(
            "model directory does not exist: {}",
            model_dir.display()
        )));
    }
    let mut files = Vec::new();
    collect_files(model_dir, 0, &mut files);
    files.sort();

    let mut vad_path: Option<PathBuf> = None;
    let mut lid_path: Option<PathBuf> = None;
    let mut para_path: Option<PathBuf> = None;
    let mut packs: Vec<PathBuf> = Vec::new();

    for path in files {
        let lower = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if lower == "silero_vad.onnx.gz" || lower == "silero_vad.onnx" {
            if vad_path.is_none() || lower.ends_with(".onnx") {
                vad_path = Some(path);
            }
        } else if lower == "tinylid.bin.gz" || lower == "tinylid.bin" {
            if lid_path.is_none() || lower.ends_with(".bin") {
                lid_path = Some(path);
            }
        } else if lower == "tinypar.tpar.gz" || lower == "tinypar.tpar" {
            if para_path.is_none() || lower.ends_with(".tpar") {
                para_path = Some(path);
            }
        } else if lower.ends_with(".tzf.gz") || lower.ends_with(".tzf") {
            packs.push(path);
        }
    }

    let vad_path = vad_path.ok_or_else(|| {
        WorkerError::Runtime(format!(
            "missing silero_vad.onnx(.gz) in {}",
            model_dir.display()
        ))
    })?;

    packs.sort_by(|a, b| pack_priority(a).cmp(&pack_priority(b)).then_with(|| a.cmp(b)));
    let mut lang_to_pack: BTreeMap<String, PathBuf> = BTreeMap::new();
    for pack in packs {
        for lang in parse_pack_languages(&pack) {
            lang_to_pack.entry(lang).or_insert_with(|| pack.clone());
        }
    }
    if lang_to_pack.is_empty() {
        return Err(WorkerError::Runtime(format!(
            "no TinyASR .tzf(.gz) language packs found in {}",
            model_dir.display()
        )));
    }

    Ok(DiscoveredAssets {
        vad_path,
        lid_path,
        para_path,
        lang_to_pack,
    })
}

/// Resample mono `f32` audio to 16 kHz for TinyASR.
#[must_use]
pub fn resample_to_16k(samples: &[f32], src_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || src_sr == SAMPLE_RATE {
        return samples.to_vec();
    }
    let ratio = f64::from(src_sr) / f64::from(SAMPLE_RATE);
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let last_idx = samples.len() - 1;
    let mut output = Vec::with_capacity(out_len);

    if src_sr > SAMPLE_RATE {
        let half_window = (ratio * 0.5).ceil() as usize;
        for out_i in 0..out_len {
            let center = (out_i as f64) * ratio;
            let base = center.round() as isize;
            let start = base.saturating_sub(half_window as isize).max(0) as usize;
            let end = (base + half_window as isize).min(last_idx as isize) as usize;
            let mut sum = 0.0_f32;
            let mut count = 0_usize;
            for &s in &samples[start..=end] {
                sum += s;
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
            output.push(samples[idx] + (samples[idx + 1] - samples[idx]) * frac);
        }
    }
    output
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Convert a decoded piece of TinyASR `Word`s into a single [`TranscriptionSegment`].
#[must_use]
pub fn format_words_segment(words: &[Word]) -> Option<TranscriptionSegment> {
    if words.is_empty() {
        return None;
    }
    let mut text = String::new();
    for (idx, w) in words.iter().enumerate() {
        if w.text.is_empty() {
            continue;
        }
        if idx > 0 && !w.join && !text.is_empty() && !text.ends_with(' ') && !text.ends_with('\n') {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let start = f64::from(words.first().map(|w| w.start).unwrap_or(0.0)).max(0.0);
    let end = f64::from(words.last().map(|w| w.end).unwrap_or(0.0)).max(start);
    Some(TranscriptionSegment {
        start: round3(start),
        end: round3(end),
        text: trimmed.to_string(),
    })
}

fn resolve_model_lang_code(models: &Models, target_lang: &str) -> Result<String, WorkerError> {
    let available = models.langs();
    let norm = normalize_language_code(target_lang);
    if let Some(exact) = available
        .iter()
        .find(|c| c.eq_ignore_ascii_case(target_lang) || c.eq_ignore_ascii_case(&norm))
    {
        return Ok((*exact).to_string());
    }
    if let Some(prefix) = available.iter().find(|c| {
        c.split(['-', '_'])
            .next()
            .is_some_and(|base| base.eq_ignore_ascii_case(&norm))
    }) {
        return Ok((*prefix).to_string());
    }
    Err(WorkerError::Runtime(format!(
        "Language '{target_lang}' is not available in this TinyASR pack (available: {})",
        available.join(", ")
    )))
}

struct CachedPack {
    path: PathBuf,
    models: Models,
}

/// Loaded TinyASR runtime state holding shared VAD/LID/paragrapher bytes and LRU-cached packs.
pub struct TinyAsrEngine {
    vad_bytes: Vec<u8>,
    para_bytes: Option<Vec<u8>>,
    lid: Option<tinyasr::lid::Model>,
    lang_to_pack: BTreeMap<String, PathBuf>,
    default_threads: usize,
    pack_cache: Mutex<VecDeque<CachedPack>>,
}

impl TinyAsrEngine {
    /// Load TinyASR shared components and index installed `.tzf(.gz)` language packs.
    pub fn load(
        model_dir: &Path,
        _device: &str,
        config: &BTreeMap<String, Value>,
    ) -> Result<Self, WorkerError> {
        let assets = discover_assets(model_dir)?;
        let vad_bytes = read_maybe_gzip(&assets.vad_path)?;
        let para_bytes = match assets.para_path {
            Some(ref p) => read_maybe_gzip(p).ok(),
            None => None,
        };
        let default_threads = config
            .get("n_threads")
            .and_then(Value::as_u64)
            .map(|v| v.clamp(1, 32) as usize)
            .unwrap_or_else(|| {
                thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 8))
                    .unwrap_or(4)
            });

        let lid = if let Some(ref lid_path) = assets.lid_path {
            let lid_bytes = read_maybe_gzip(lid_path)?;
            let mut m = tinyasr::lid::Model::from_bytes(&lid_bytes)
                .map_err(|e| WorkerError::Runtime(format!("tinylid load failed: {e}")))?;
            let _ = m.set_vad(&vad_bytes);
            m.set_threads(default_threads);
            Some(m)
        } else {
            None
        };

        Ok(Self {
            vad_bytes,
            para_bytes,
            lid,
            lang_to_pack: assets.lang_to_pack,
            default_threads,
            pack_cache: Mutex::new(VecDeque::new()),
        })
    }

    fn resolve_target_lang(&self, requested: Option<&str>, audio_16k: &[f32]) -> Result<String, WorkerError> {
        let trimmed = requested.map(str::trim).unwrap_or("");
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            let norm = normalize_language_code(trimmed);
            if self.lang_to_pack.contains_key(&norm) {
                return Ok(norm);
            }
            let available: Vec<&str> = self.lang_to_pack.keys().map(String::as_str).collect();
            return Err(WorkerError::Runtime(format!(
                "Language '{trimmed}' is not included in the installed TinyASR pack (available: {}). Install 'TelegramMessenger/TinyASR#full' for all 75 languages.",
                available.join(", ")
            )));
        }

        let candidates: Vec<&str> = self.lang_to_pack.keys().map(String::as_str).collect();
        if candidates.len() == 1 {
            return Ok(candidates[0].to_string());
        }
        if let Some(ref lid) = self.lid
            && let Some((detected, _prob)) = lid.detect(audio_16k, &candidates)
        {
            let norm = normalize_language_code(&detected);
            if self.lang_to_pack.contains_key(&norm) {
                return Ok(norm);
            }
        }
        if self.lang_to_pack.contains_key("vi") {
            return Ok("vi".to_string());
        }
        if self.lang_to_pack.contains_key("en") {
            return Ok("en".to_string());
        }
        Ok(candidates[0].to_string())
    }

    /// Transcribe the WAV file referenced in `req` using pure-Rust TinyASR.
    pub fn transcribe(
        &self,
        req: &TranscriptionRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<TranscriptionResult, WorkerError> {
        if req.task.eq_ignore_ascii_case("translate") {
            return Err(WorkerError::Runtime(
                "TinyASR supports speech transcription only (not translation to English). Switch Task to 'Transcribe' or use a Whisper model for translation.".into(),
            ));
        }

        let (samples, sample_rate) = audio::read_wav_mono_f32(Path::new(&req.audio_path))?;
        if samples.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: req.language.clone(),
                segments: Vec::new(),
            });
        }

        // A tiny rate in a crafted header would make resampling allocate without bound.
        if sample_rate < MIN_SAMPLE_RATE {
            return Err(WorkerError::InvalidParams(format!(
                "unsupported sample rate: {sample_rate} Hz"
            )));
        }
        let audio_16k = resample_to_16k(&samples, sample_rate);
        let total_secs = (audio_16k.len() as f64 / f64::from(SAMPLE_RATE)).max(0.01);

        notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "transcribing".into(),
            progress: 0.08,
            message: Some("detecting language".into()),
        })?;

        let target_lang = self.resolve_target_lang(req.language.as_deref(), &audio_16k)?;
        let pack_path = self.lang_to_pack.get(&target_lang).cloned().ok_or_else(|| {
            WorkerError::Runtime(format!("no TinyASR pack mapped for language '{target_lang}'"))
        })?;

        let n_threads = req
            .extra_params
            .get("n_threads")
            .and_then(Value::as_u64)
            .map(|v| v.clamp(1, 32) as usize)
            .unwrap_or(self.default_threads);
        let beam = req
            .extra_params
            .get("beam")
            .and_then(Value::as_u64)
            .map(|v| v.clamp(1, 8) as usize)
            .unwrap_or(DEFAULT_BEAM);
        let prompt = req
            .extra_params
            .get("initial_prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let mut cache = self
            .pack_cache
            .lock()
            .map_err(|_| WorkerError::Runtime("tinyasr cache lock poisoned".into()))?;
        let existing_pos = cache.iter().position(|entry| entry.path == pack_path);
        let entry_idx = if let Some(pos) = existing_pos {
            let entry = cache.remove(pos).unwrap();
            cache.push_back(entry);
            cache.len() - 1
        } else {
            notifier.progress(&ProgressNotification {
                job_id: None,
                stage: "transcribing".into(),
                progress: 0.12,
                message: Some(format!("loading tinyasr pack ({target_lang})")),
            })?;
            let asr_bytes = read_maybe_gzip(&pack_path)?;
            let mut models = Models::load(Files {
                asr: &asr_bytes,
                vad: &self.vad_bytes,
            })
            .map_err(|e| WorkerError::Runtime(format!("tinyasr load failed: {e}")))?;
            if let Some(ref para) = self.para_bytes {
                let _ = models.set_para(Some(para));
            }
            if cache.len() >= MAX_CACHED_PACKS {
                cache.pop_front();
            }
            cache.push_back(CachedPack {
                path: pack_path,
                models,
            });
            cache.len() - 1
        };

        let models = &mut cache[entry_idx].models;
        models.set_threads(n_threads);
        let models = &*models;
        let model_lang = resolve_model_lang_code(models, &target_lang)?;
        let mut tx = Transcription::new(models, &model_lang, beam)
            .map_err(|e| WorkerError::Runtime(format!("tinyasr init failed: {e}")))?;
        if let Some(p) = prompt {
            tx.set_context(&[(p, 1.5)], DEFAULT_CONTEXT_SCORE);
        }

        let mut segments = Vec::new();
        let mut texts = Vec::new();

        for chunk in audio_16k.chunks(CHUNK_SAMPLES) {
            tx.push(chunk);
            while let Some(words) = tx.next() {
                if let Some(seg) = format_words_segment(&words) {
                    texts.push(seg.text.clone());
                    segments.push(seg);
                }
                let frac = (f64::from(tx.position()) / total_secs).clamp(0.0, 1.0);
                let _ = notifier.progress(&ProgressNotification {
                    job_id: None,
                    stage: "transcribing".into(),
                    progress: (0.15 + frac * 0.78) as f32,
                    message: Some(format!("transcribing ({target_lang})")),
                });
            }
        }
        tx.finish();
        for words in tx {
            if let Some(seg) = format_words_segment(&words) {
                texts.push(seg.text.clone());
                segments.push(seg);
            }
        }

        notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "transcribing".into(),
            progress: 0.98,
            message: Some("finalizing segments".into()),
        })?;

        Ok(TranscriptionResult {
            text: texts.join(" ").trim().to_string(),
            language: Some(target_lang),
            segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn parse_pack_languages_extracts_codes_and_prefers_primary_en_pack() {
        assert_eq!(parse_pack_languages(Path::new("models/vi.tzf.gz")), vec!["vi"]);
        assert_eq!(
            parse_pack_languages(Path::new("models/en-es-it-pt.tzf.gz")),
            vec!["en", "es", "it", "pt"]
        );
        assert_eq!(parse_pack_languages(Path::new("zh.tzf")), vec!["zh"]);
        assert!(
            pack_priority(Path::new("models/en-es-it-pt.tzf.gz"))
                < pack_priority(Path::new("models/en-ru-uk.tzf.gz"))
        );
        assert!(
            pack_priority(Path::new("models/en-ru-uk.tzf.gz"))
                < pack_priority(Path::new("models/en-fa.tzf.gz"))
        );
    }

    #[test]
    fn normalize_language_code_maps_aliases_and_regions() {
        assert_eq!(normalize_language_code("vi-VN"), "vi");
        assert_eq!(normalize_language_code("ZH_CN"), "zh");
        assert_eq!(normalize_language_code("cmn"), "zh");
        assert_eq!(normalize_language_code("nb"), "no");
        assert_eq!(normalize_language_code("en-US"), "en");
        assert_eq!(normalize_language_code("iw"), "he");
    }

    #[test]
    fn format_words_respects_join_flag_and_timestamps() {
        let words = vec![
            Word {
                text: "Xin".into(),
                start: 0.1234,
                end: 0.35,
                join: false,
            },
            Word {
                text: "chào".into(),
                start: 0.36,
                end: 0.62,
                join: false,
            },
            Word {
                text: ",".into(),
                start: 0.62,
                end: 0.65,
                join: true,
            },
            Word {
                text: "bạn!".into(),
                start: 0.70,
                end: 1.05,
                join: false,
            },
        ];
        let seg = format_words_segment(&words).unwrap();
        assert_eq!(seg.text, "Xin chào, bạn!");
        assert!((seg.start - 0.123).abs() < f64::EPSILON);
        assert!((seg.end - 1.05).abs() < f64::EPSILON);
    }

    #[test]
    fn read_maybe_gzip_decompresses_gzip_and_passes_raw_bytes() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("vs_tinyasr_test_{nanos}"));
        fs::create_dir_all(&dir).unwrap();

        let raw_path = dir.join("sample.bin");
        fs::write(&raw_path, b"hello tinyasr").unwrap();
        assert_eq!(read_maybe_gzip(&raw_path).unwrap(), b"hello tinyasr");

        let gz_path = dir.join("sample.tzf.gz");
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"compressed payload").unwrap();
        fs::write(&gz_path, enc.finish().unwrap()).unwrap();
        assert_eq!(read_maybe_gzip(&gz_path).unwrap(), b"compressed payload");

        let _ = fs::remove_dir_all(&dir);
    }
}
