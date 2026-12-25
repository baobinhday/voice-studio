// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! PCM16 mono WAV I/O and pure-Rust in-process WSOLA pitch-preserving time-stretch.

use std::fs;
use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

use crate::error::WorkerError;

/// Convert one normalized float32 sample to PCM16, mapping non-finite input to silence.
#[must_use]
pub fn sample_to_pcm16(sample: f32) -> i16 {
    let clamped = if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (clamped * 32767.0).round() as i16
}

/// Write normalized float32 samples (`[-1.0, 1.0]`) as a mono PCM16 WAV file.
///
/// Returns the written audio duration in seconds.
pub fn write_wav_mono_pcm16(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
) -> Result<f64, WorkerError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &sample in samples {
        writer.write_sample(sample_to_pcm16(sample))?;
    }
    writer.finalize()?;

    let duration = samples.len() as f64 / f64::from(sample_rate.max(1));
    Ok(duration)
}

/// Read a WAV file into mono `f32` samples normalized to `[-1.0, 1.0]`.
///
/// Returns `(samples, sample_rate)`.
pub fn read_wav_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), WorkerError> {
    let reader = WavReader::open(path)?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels.max(1));

    let interleaved: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .into_samples::<f32>()
            .map(|res| res.map_err(WorkerError::from))
            .collect::<Result<Vec<_>, _>>()?,
        SampleFormat::Int => {
            let max_val = match spec.bits_per_sample {
                8 => 127.0_f32,
                16 => 32768.0_f32,
                24 => 8_388_608.0_f32,
                32 => 2_147_483_648.0_f32,
                other => {
                    return Err(WorkerError::Runtime(format!(
                        "unsupported pcm bit depth: {other}"
                    )));
                }
            };
            reader
                .into_samples::<i32>()
                .map(|res| res.map(|v| v as f32 / max_val).map_err(WorkerError::from))
                .collect::<Result<Vec<_>, _>>()?
        }
    };

    if channels == 1 {
        return Ok((interleaved, spec.sample_rate));
    }

    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    let inv_ch = 1.0 / channels as f32;
    for chunk in interleaved.chunks_exact(channels) {
        let sum: f32 = chunk.iter().copied().sum();
        mono.push(sum * inv_ch);
    }
    Ok((mono, spec.sample_rate))
}

/// Pitch-preserving in-process WSOLA time-stretch (replaces per-chunk `ffmpeg atempo`).
///
/// `speed > 1.0` produces shorter (faster) audio; `speed < 1.0` produces longer (slower) audio.
#[must_use]
pub fn time_stretch_wsola(input: &[f32], sample_rate: u32, speed: f32) -> Vec<f32> {
    let clamped_speed = if speed.is_finite() {
        speed.clamp(0.25, 4.0)
    } else {
        1.0
    };
    if (clamped_speed - 1.0).abs() <= 1e-3 || input.is_empty() {
        return input.to_vec();
    }

    let sr = sample_rate.max(8_000) as usize;
    let window_len = ((sr * 25) / 1000).max(128) & !1; // ~25ms even window
    let half_win = window_len / 2; // 50% overlap-add with Hann window
    let search_radius = ((sr * 12) / 1000).max(32);

    if input.len() <= window_len {
        return input.to_vec();
    }

    let hann: Vec<f32> = (0..window_len)
        .map(|i| {
            let phase = (std::f32::consts::PI * 2.0 * i as f32) / window_len as f32;
            0.5 * (1.0 - phase.cos())
        })
        .collect();

    let est_out = ((input.len() as f32) / clamped_speed).ceil() as usize + window_len;
    let mut output = vec![0.0_f32; est_out];
    let mut out_pos: usize = 0;
    let mut expected_in: f64 = 0.0;
    let analysis_hop = half_win as f64 * f64::from(clamped_speed);
    let max_start = input.len() - window_len;

    // Seed first frame directly.
    for (dst, (&src, &w)) in output[..window_len]
        .iter_mut()
        .zip(input[..window_len].iter().zip(hann.iter()))
    {
        *dst += src * w;
    }
    let mut prev_tail_start = half_win;
    out_pos += half_win;
    expected_in += analysis_hop;

    while expected_in < max_start as f64 {
        let center = expected_in.round() as usize;
        let lo = center.saturating_sub(search_radius);
        let hi = (center + search_radius).min(max_start);

        let ref_slice = &input[prev_tail_start..prev_tail_start + half_win];
        let mut best_pos = center.min(max_start);
        let mut best_score = f32::NEG_INFINITY;

        // Cross-correlation on the overlap half to align waveform phase and avoid clicks.
        for cand in (lo..=hi).step_by(2) {
            let cand_slice = &input[cand..cand + half_win];
            let mut dot = 0.0_f32;
            let mut energy = 1e-6_f32;
            for (&a, &b) in ref_slice.iter().zip(cand_slice.iter()) {
                dot += a * b;
                energy += b * b;
            }
            let score = dot / energy.sqrt();
            if score > best_score {
                best_score = score;
                best_pos = cand;
            }
        }

        if out_pos + window_len > output.len() {
            output.resize(out_pos + window_len, 0.0);
        }
        for (dst, (&src, &w)) in output[out_pos..out_pos + window_len]
            .iter_mut()
            .zip(input[best_pos..best_pos + window_len].iter().zip(hann.iter()))
        {
            *dst += src * w;
        }

        prev_tail_start = (best_pos + half_win).min(input.len() - half_win);
        out_pos += half_win;
        expected_in += analysis_hop;
    }

    output.truncate(out_pos + half_win);
    for sample in &mut output {
        *sample = sample.clamp(-1.0, 1.0);
    }
    output
}
