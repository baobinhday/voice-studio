//! Live PCM16 delivery of a TTS job, producing the same samples as the stitched output file.

use tokio::sync::mpsc::UnboundedSender;

use crate::media::{MAX_PAUSE_SEC, crossfade_bytes, crossfade_pcm16};

/// One piece of little-endian PCM16 audio, ready to send to a client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmChunk {
    pub sample_rate: u32,
    pub channels: u16,
    pub data: Vec<u8>,
}

/// Forwards segment audio as it arrives, joining segments the way `stitch_wav_files` does.
///
/// Segments without a pause are crossfaded, so the end of such a segment is held back until the
/// next one starts.
pub struct PcmStreamer {
    tx: UnboundedSender<PcmChunk>,
    sample_rate: u32,
    channels: u16,
    pending: Vec<u8>,
    held_tail: Vec<u8>,
    segment_has_audio: bool,
}

impl PcmStreamer {
    #[must_use]
    pub fn new(tx: UnboundedSender<PcmChunk>) -> Self {
        Self {
            tx,
            sample_rate: 24_000,
            channels: 1,
            pending: Vec::new(),
            held_tail: Vec::new(),
            segment_has_audio: false,
        }
    }

    /// Whether the current segment has already produced live audio.
    #[must_use]
    pub const fn segment_has_audio(&self) -> bool {
        self.segment_has_audio
    }

    /// Add audio belonging to the current segment.
    pub fn push(&mut self, pcm: &[u8], sample_rate: u32, channels: u16) {
        self.sample_rate = sample_rate;
        self.channels = channels.max(1);
        self.segment_has_audio = true;
        self.pending.extend_from_slice(pcm);
        let xfade = crossfade_bytes(self.sample_rate, self.channels);
        if !self.held_tail.is_empty() {
            if self.pending.len() < xfade * 2 {
                return;
            }
            crossfade_pcm16(&self.held_tail, &mut self.pending[..xfade], self.channels);
            self.held_tail.clear();
        }
        self.send_all_but(xfade);
    }

    /// Close the current segment, followed by `pause_sec` of silence.
    pub fn end_segment(&mut self, pause_sec: f64) {
        self.segment_has_audio = false;
        // The segment was too short to crossfade: play it right after the previous one.
        let tail = std::mem::take(&mut self.held_tail);
        self.send(tail);
        if pause_sec > 0.0 {
            self.send_all_but(0);
            let frames =
                (f64::from(self.sample_rate) * pause_sec.min(MAX_PAUSE_SEC)).round() as usize;
            self.send(vec![0; frames * usize::from(self.channels) * 2]);
            return;
        }
        let xfade = crossfade_bytes(self.sample_rate, self.channels);
        if self.pending.len() >= xfade {
            self.send_all_but(xfade);
            self.held_tail = std::mem::take(&mut self.pending);
        } else {
            self.send_all_but(0);
        }
    }

    /// Send whatever is still held back after the last segment.
    pub fn finish(&mut self) {
        let tail = std::mem::take(&mut self.held_tail);
        self.send(tail);
        self.send_all_but(0);
    }

    fn send_all_but(&mut self, keep: usize) {
        let ready = self.pending.len().saturating_sub(keep);
        let data = self.pending.drain(..ready).collect();
        self.send(data);
    }

    fn send(&self, data: Vec<u8>) {
        if !data.is_empty() {
            let _ = self.tx.send(PcmChunk {
                sample_rate: self.sample_rate,
                channels: self.channels,
                data,
            });
        }
    }
}

/// WAV header for a stream whose length is not known yet.
#[must_use]
pub fn streaming_wav_header(sample_rate: u32, channels: u16) -> Vec<u8> {
    let block_align = channels * 2;
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF\xff\xff\xff\xffWAVEfmt ");
    header.extend_from_slice(&16_u32.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&channels.to_le_bytes());
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
    header.extend_from_slice(&block_align.to_le_bytes());
    header.extend_from_slice(&16_u16.to_le_bytes());
    header.extend_from_slice(b"data\xff\xff\xff\xff");
    header
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::{read_wav_data, stitch_wav_files, write_pcm16_wav};
    use tokio::sync::mpsc::unbounded_channel;

    fn tone(frames: usize, step: i32) -> Vec<u8> {
        (0..frames as i32)
            .flat_map(|i| (((i * step) % 20_000 - 10_000) as i16).to_le_bytes())
            .collect()
    }

    #[test]
    fn streamed_audio_matches_stitched_file() {
        let tmp = tempfile::tempdir().unwrap();
        // Long, crossfaded, too short to crossfade, then paused segments.
        let segments = [
            (tone(9_000, 37), 0.0),
            (tone(7_001, 53), 0.0),
            (tone(500, 11), 0.25),
            (tone(6_000, 91), 0.0),
        ];
        let (tx, mut rx) = unbounded_channel();
        let mut streamer = PcmStreamer::new(tx);
        let mut files = Vec::new();
        for (i, (pcm, pause)) in segments.iter().enumerate() {
            let path = tmp.path().join(format!("{i}.wav"));
            write_pcm16_wav(&path, pcm, 48_000, 1).unwrap();
            files.push((path, *pause));
            for part in pcm.chunks(1_234) {
                streamer.push(part, 48_000, 1);
            }
            assert!(streamer.segment_has_audio());
            streamer.end_segment(*pause);
            assert!(!streamer.segment_has_audio());
        }
        streamer.finish();
        drop(streamer);

        let mut streamed = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            streamed.extend(chunk.data);
        }
        let out = tmp.path().join("out.wav");
        stitch_wav_files(&files, &out).unwrap();
        assert_eq!(streamed, read_wav_data(&out).unwrap().1);
    }

    #[test]
    fn header_describes_open_ended_pcm16() {
        let header = streaming_wav_header(48_000, 1);
        assert_eq!(header.len(), 44);
        assert_eq!(&header[24..28], &48_000_u32.to_le_bytes());
        assert_eq!(&header[28..32], &96_000_u32.to_le_bytes());
        assert_eq!(&header[40..44], &[0xff; 4]);
    }
}
