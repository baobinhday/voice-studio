//! Specialized Rust native worker binary for GGML Whisper STT models (`whisper-rs`).

mod whisper_engine;

use std::path::Path;

use native_worker_rpc::{
    LoadParams, NativeWorker, NotificationSender, TranscriptionRequest, TranscriptionResult,
    WorkerError, run_stdio_worker,
};

use whisper_engine::WhisperEngine;

struct WhisperWorker {
    engine: Option<WhisperEngine>,
}

impl WhisperWorker {
    const fn new() -> Self {
        Self { engine: None }
    }
}

impl NativeWorker for WhisperWorker {
    fn load(&mut self, params: &LoadParams) -> Result<(), WorkerError> {
        self.engine = None;
        let model_dir = Path::new(&params.model_dir);
        let engine = WhisperEngine::load(model_dir, &params.device, &params.config)?;
        self.engine = Some(engine);
        Ok(())
    }

    fn transcribe(
        &mut self,
        params: &TranscriptionRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<TranscriptionResult, WorkerError> {
        let engine = self.engine.as_ref().ok_or(WorkerError::NotLoaded)?;
        engine.transcribe(params, notifier)
    }

    fn unload(&mut self) {
        self.engine = None;
    }
}

fn main() {
    let mut worker = WhisperWorker::new();
    if let Err(err) = run_stdio_worker(&mut worker) {
        eprintln!("vs-worker-whisper fatal error: {err}");
        std::process::exit(1);
    }
}
