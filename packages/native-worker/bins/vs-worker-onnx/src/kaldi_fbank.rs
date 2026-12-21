//! Pure-Rust audio helpers for VieNeu-TTS v3 Turbo zero-shot voice cloning:
//! edge silence trimming, windowed-sinc resampling, and 80-bin Kaldi log-mel fbank.

use std::f32::consts::PI;

use native_worker_rpc::WorkerError;

const SPEAKER_SAMPLE_RATE: u32 = 16_000;
const FRAME_LENGTH: usize = 400; // 25 ms @ 16 kHz
const FRAME_SHIFT: usize = 160; // 10 ms @ 16 kHz
const FFT_SIZE: usize = 512;
const NUM_MEL_BINS: usize = 80;
const LOW_FREQ_HZ: f32 = 20.0;
const HIGH_FREQ_HZ: f32 = 8_000.0;
const PREEMPH_COEFF: f32 = 0.97;
const LOG_ENERGY_FLOOR: f32 = 1.192_092_9e-7; // f32::EPSILON

/// Trim leading and trailing silence using a 10 ms safety margin.
#[must_use]
pub fn trim_silence_edges(samples: &[f32], sample_rate: u32, threshold: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    let first = samples.iter().position(|&s| s.abs() > threshold);
    let last = samples.iter().rposition(|&s| s.abs() > threshold);
    let (Some(start_raw), Some(end_raw)) = (first, last) else {
        return samples.to_vec();
    };
    let margin = (sample_rate as usize) / 100; // 10 ms
    let start = start_raw.saturating_sub(margin);
    let end = (end_raw + 1 + margin).min(samples.len());
    samples[start..end].to_vec()
}

/// Resample mono audio via a Blackman-windowed sinc kernel (radius 8).
#[must_use]
pub fn resample_audio(samples: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if samples.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return samples.to_vec();
    }

    let ratio = f64::from(dst_sr) / f64::from(src_sr);
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let radius = 8.0_f64;
    let inv_ratio = 1.0 / ratio;
    let support = radius / cutoff;

    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let center = (i as f64) * inv_ratio;
        let lo = (center - support).ceil().max(0.0) as isize;
        let hi = (center + support).floor().min((samples.len() - 1) as f64) as isize;

        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for idx in lo..=hi {
            let x = (idx as f64) - center;
            let scaled = x * cutoff;
            if scaled.abs() >= radius {
                continue;
            }
            let sinc = if scaled.abs() < 1e-8 {
                1.0
            } else {
                let px = std::f64::consts::PI * scaled;
                px.sin() / px
            };
            let t = (scaled + radius) / (2.0 * radius);
            let blackman = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * t).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * t).cos();
            let w = sinc * blackman;
            acc += f64::from(samples[idx as usize]) * w;
            w_sum += w;
        }
        let val = if w_sum.abs() > 1e-12 {
            (acc / w_sum) as f32
        } else {
            0.0
        };
        out.push(val);
    }
    out
}

fn hz_to_mel(hz: f32) -> f32 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn build_mel_filterbank(n_fft: usize, sample_rate: u32, n_mels: usize) -> Vec<Vec<(usize, f32)>> {
    let n_bins = n_fft / 2 + 1;
    let fft_bin_width = sample_rate as f32 / n_fft as f32;
    let mel_low = hz_to_mel(LOW_FREQ_HZ);
    let mel_high = hz_to_mel(HIGH_FREQ_HZ);
    let mel_delta = (mel_high - mel_low) / ((n_mels + 1) as f32);

    let mut bins = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let left_mel = mel_low + (m as f32) * mel_delta;
        let center_mel = mel_low + ((m + 1) as f32) * mel_delta;
        let right_mel = mel_low + ((m + 2) as f32) * mel_delta;

        let mut weights = Vec::new();
        for k in 0..n_bins {
            let freq = (k as f32) * fft_bin_width;
            let mel = hz_to_mel(freq);
            let up = (mel - left_mel) / (center_mel - left_mel);
            let down = (right_mel - mel) / (right_mel - center_mel);
            let w = up.min(down);
            if w > 0.0 {
                weights.push((k, w));
            }
        }
        bins.push(weights);
    }
    bins
}

/// In-place radix-2 Cooley-Tukey FFT on power-of-two slices `(re, im)`.
fn fft_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut start = 0usize;
        while start < n {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let even = start + k;
                let odd = even + half;
                let t_re = re[odd] * w_re - im[odd] * w_im;
                let t_im = re[odd] * w_im + im[odd] * w_re;
                re[odd] = re[even] - t_re;
                im[odd] = im[even] - t_im;
                re[even] += t_re;
                im[even] += t_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// Extract 80-bin mean-normalized Kaldi log-mel filterbank features at 16 kHz.
///
/// Returns `(num_frames, flat_features)` of length `num_frames * 80`.
pub fn extract_speaker_fbank_16k(
    samples: &[f32],
    sample_rate: u32,
) -> Result<(usize, Vec<f32>), WorkerError> {
    let wav = if sample_rate == SPEAKER_SAMPLE_RATE {
        samples.to_vec()
    } else {
        resample_audio(samples, sample_rate, SPEAKER_SAMPLE_RATE)
    };
    if wav.len() < FRAME_LENGTH {
        return Err(WorkerError::Runtime(format!(
            "reference audio too short for speaker fbank ({} samples @ 16 kHz < {FRAME_LENGTH})",
            wav.len()
        )));
    }

    let num_frames = 1 + (wav.len() - FRAME_LENGTH) / FRAME_SHIFT;
    let povey: Vec<f32> = (0..FRAME_LENGTH)
        .map(|i| {
            let hann = 0.5 - 0.5 * ((2.0 * PI * (i as f32)) / ((FRAME_LENGTH - 1) as f32)).cos();
            hann.max(0.0).powf(0.85)
        })
        .collect();
    let mel_fb = build_mel_filterbank(FFT_SIZE, SPEAKER_SAMPLE_RATE, NUM_MEL_BINS);

    let mut features = vec![0.0_f32; num_frames * NUM_MEL_BINS];
    let mut re = vec![0.0_f32; FFT_SIZE];
    let mut im = vec![0.0_f32; FFT_SIZE];
    let mut power = vec![0.0_f32; FFT_SIZE / 2 + 1];

    for f in 0..num_frames {
        let off = f * FRAME_SHIFT;
        let frame = &wav[off..off + FRAME_LENGTH];

        let mean: f32 = frame.iter().copied().sum::<f32>() / (FRAME_LENGTH as f32);
        let mut prev = frame[0] - mean;
        for i in 0..FFT_SIZE {
            re[i] = 0.0;
            im[i] = 0.0;
        }
        // Kaldi preemphasis with edge replication: s[0] -= coeff * s[0].
        for i in 0..FRAME_LENGTH {
            let cur = frame[i] - mean;
            let pre = cur - PREEMPH_COEFF * prev;
            prev = cur;
            re[i] = pre * povey[i];
        }

        fft_in_place(&mut re, &mut im);
        for k in 0..power.len() {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }

        let row = &mut features[f * NUM_MEL_BINS..(f + 1) * NUM_MEL_BINS];
        for (m, weights) in mel_fb.iter().enumerate() {
            let mut energy = 0.0_f32;
            for &(bin, w) in weights {
                energy += power[bin] * w;
            }
            row[m] = energy.max(LOG_ENERGY_FLOOR).ln();
        }
    }

    // Per-bin CMN (`mean_norm = true`) matching `speaker/fbank.py`.
    let inv_frames = 1.0 / (num_frames as f32);
    for m in 0..NUM_MEL_BINS {
        let mut sum = 0.0_f32;
        for f in 0..num_frames {
            sum += features[f * NUM_MEL_BINS + m];
        }
        let bin_mean = sum * inv_frames;
        for f in 0..num_frames {
            features[f * NUM_MEL_BINS + m] -= bin_mean;
        }
    }

    Ok((num_frames, features))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_detects_pure_sine_peak() {
        let n = 64;
        let target_bin = 5usize;
        let mut re: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * (target_bin as f32) * (i as f32) / (n as f32)).cos())
            .collect();
        let mut im = vec![0.0_f32; n];
        fft_in_place(&mut re, &mut im);
        let peak_bin = (0..n / 2)
            .max_by(|&a, &b| {
                let ma = re[a] * re[a] + im[a] * im[a];
                let mb = re[b] * re[b] + im[b] * im[b];
                ma.total_cmp(&mb)
            })
            .unwrap();
        assert_eq!(peak_bin, target_bin);
    }

    #[test]
    fn resampler_produces_expected_length() {
        let input: Vec<f32> = (0..4800)
            .map(|i| (2.0 * PI * 440.0 * (i as f32) / 48_000.0).sin())
            .collect();
        let out = resample_audio(&input, 48_000, 16_000);
        assert_eq!(out.len(), 1600);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fbank_returns_zero_mean_80_bins() {
        let input: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * PI * 220.0 * (i as f32) / 16_000.0).sin() * 0.25)
            .collect();
        let (frames, feat) = extract_speaker_fbank_16k(&input, 16_000).unwrap();
        assert_eq!(frames, 98);
        assert_eq!(feat.len(), frames * NUM_MEL_BINS);
        assert!(feat.iter().all(|v| v.is_finite()));
        for m in 0..NUM_MEL_BINS {
            let col_mean: f32 =
                (0..frames).map(|f| feat[f * NUM_MEL_BINS + m]).sum::<f32>() / (frames as f32);
            assert!(col_mean.abs() < 1e-4, "bin {m} mean not normalized: {col_mean}");
        }
    }
}
