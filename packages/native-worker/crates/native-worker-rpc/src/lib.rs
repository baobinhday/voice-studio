//! Shared JSON-RPC 2.0 protocol, stdout isolation, WAV I/O, and DSP helpers for native workers.

pub mod audio;
pub mod error;
pub mod protocol;
pub mod stdio;

use std::io::{self, BufReader, BufWriter};

pub use error::WorkerError;
pub use protocol::{
    AudioChunkNotification, LoadParams, ProgressNotification, SynthesisRequest, SynthesisResult,
    TranscriptionRequest, TranscriptionResult, TranscriptionSegment, VoiceInfo,
};
pub use stdio::{NotificationSender, isolate_rpc_stdout, run_rpc_loop};

/// Trait implemented by each specialized native worker binary (`onnx`, `whisper`, `gguf`).
pub trait NativeWorker {
    /// Load model weights into memory or mmap them for the requested device.
    fn load(&mut self, params: &LoadParams) -> Result<(), WorkerError>;

    /// Synthesize speech audio to `params.output_path`.
    fn synthesize(
        &mut self,
        _params: &SynthesisRequest,
        _notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        Err(WorkerError::Unsupported("synthesize not supported by this worker".into()))
    }

    /// Transcribe audio at `params.audio_path`.
    fn transcribe(
        &mut self,
        _params: &TranscriptionRequest,
        _notifier: &mut NotificationSender<'_>,
    ) -> Result<TranscriptionResult, WorkerError> {
        Err(WorkerError::Unsupported("transcribe not supported by this worker".into()))
    }

    /// List built-in preset voices provided by the loaded model.
    fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
        Ok(Vec::new())
    }

    /// Release model weights and reset internal state.
    fn unload(&mut self);
}

/// Isolate stdout (`fd 1 -> fd 2`) and run the worker JSON-RPC 2.0 loop until EOF or `shutdown`.
pub fn run_stdio_worker<W: NativeWorker>(worker: &mut W) -> Result<(), WorkerError> {
    let rpc_out = isolate_rpc_stdout()?;
    let stdin = io::stdin();
    let reader = BufReader::new(stdin.lock());
    let writer = BufWriter::new(rpc_out);
    run_rpc_loop(worker, reader, writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    struct FakeWorker {
        loaded: bool,
    }

    impl NativeWorker for FakeWorker {
        fn load(&mut self, _params: &LoadParams) -> Result<(), WorkerError> {
            self.loaded = true;
            Ok(())
        }

        fn synthesize(
            &mut self,
            params: &SynthesisRequest,
            notifier: &mut NotificationSender<'_>,
        ) -> Result<SynthesisResult, WorkerError> {
            if !self.loaded {
                return Err(WorkerError::NotLoaded);
            }
            notifier.progress(&ProgressNotification {
                job_id: Some("j1".into()),
                stage: "generating".into(),
                progress: 0.5,
                message: Some("halfway".into()),
            })?;
            Ok(SynthesisResult {
                audio_path: params.output_path.clone(),
                sample_rate: 24_000,
                duration_sec: 1.25,
            })
        }

        fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
            Ok(vec![VoiceInfo {
                id: "maichi".into(),
                name: "Mai Chi".into(),
                description: "vi, female".into(),
                language: "vi".into(),
                is_default: true,
            }])
        }

        fn unload(&mut self) {
            self.loaded = false;
        }
    }

    #[test]
    fn rpc_loop_handles_notifications_and_lifecycle() {
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"load","params":{"model_dir":"/tmp/m","device":"cpu"}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"synthesize","params":{"text":"xin chao","output_path":"/tmp/o.wav"}}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"list_voices","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"bogus","params":{}}"#,
            r#"{"jsonrpc":"2.0","id":6,"method":"shutdown","params":{}}"#,
        ]
        .join("\n")
            + "\n";

        let mut worker = FakeWorker { loaded: false };
        let mut out = Vec::new();
        run_rpc_loop(&mut worker, Cursor::new(input.as_bytes()), &mut out).unwrap();

        let lines: Vec<serde_json::Value> = String::from_utf8(out)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();

        assert_eq!(lines.len(), 7);
        assert_eq!(lines[0]["result"]["status"], "ok");
        assert_eq!(lines[1]["result"]["loaded"], true);
        assert_eq!(lines[2]["method"], "notifications/progress");
        assert!(lines[2].get("id").is_none());
        assert_eq!(lines[3]["id"], 3);
        assert_eq!(lines[3]["result"]["sample_rate"], 24_000);
        assert_eq!(lines[4]["result"]["voices"][0]["id"], "maichi");
        assert_eq!(lines[5]["error"]["code"], -32601);
        assert_eq!(lines[6]["result"]["shutdown"], true);
        assert!(!worker.loaded);
    }

    #[test]
    fn wav_round_trip_and_wsola_stretch_ratio() {
        let sr = 24_000_u32;
        let samples: Vec<f32> = (0..sr)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();

        let tmp = std::env::temp_dir().join("vs_native_rpc_test.wav");
        let dur = audio::write_wav_mono_pcm16(&tmp, &samples, sr).unwrap();
        assert!((dur - 1.0).abs() < 0.01);

        let (decoded, decoded_sr) = audio::read_wav_mono_f32(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(decoded_sr, sr);
        assert_eq!(decoded.len(), samples.len());

        let faster = audio::time_stretch_wsola(&samples, sr, 1.5);
        let ratio = faster.len() as f64 / samples.len() as f64;
        assert!(
            (ratio - (1.0 / 1.5)).abs() < 0.08,
            "expected ~0.667 length ratio, got {ratio}"
        );

        let slower = audio::time_stretch_wsola(&samples, sr, 0.75);
        let slow_ratio = slower.len() as f64 / samples.len() as f64;
        assert!(
            (slow_ratio - (1.0 / 0.75)).abs() < 0.1,
            "expected ~1.333 length ratio, got {slow_ratio}"
        );
    }
}
