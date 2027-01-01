//! Specialized Rust native worker binary for TinyASR Zipformer/Zapformer INT4 STT models.

mod tinyasr_engine;

use std::path::Path;

use native_worker_rpc::{
    LoadParams, NativeWorker, NotificationSender, TranscriptionRequest, TranscriptionResult,
    WorkerError, run_stdio_worker,
};

use tinyasr_engine::TinyAsrEngine;

struct TinyAsrWorker {
    engine: Option<TinyAsrEngine>,
}

impl TinyAsrWorker {
    const fn new() -> Self {
        Self { engine: None }
    }
}

impl NativeWorker for TinyAsrWorker {
    fn load(&mut self, params: &LoadParams) -> Result<(), WorkerError> {
        self.engine = None;
        let model_dir = Path::new(&params.model_dir);
        let engine = TinyAsrEngine::load(model_dir, &params.device, &params.config)?;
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
    let mut worker = TinyAsrWorker::new();
    if let Err(err) = run_stdio_worker(&mut worker) {
        eprintln!("vs-worker-tinyasr fatal error: {err}");
        std::process::exit(1);
    }
}
