//! Specialized Rust native worker binary for ONNX TTS engines (`ZeroTTS`, future `Kokoro-ONNX`).

mod npy;
mod zerotts;

use std::path::Path;

use native_worker_rpc::{
    LoadParams, NativeWorker, NotificationSender, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError, run_stdio_worker,
};

use zerotts::ZeroTtsEngine;

struct OnnxWorker {
    engine: Option<ZeroTtsEngine>,
}

impl OnnxWorker {
    const fn new() -> Self {
        Self { engine: None }
    }
}

impl NativeWorker for OnnxWorker {
    fn load(&mut self, params: &LoadParams) -> Result<(), WorkerError> {
        self.engine = None;
        let model_dir = Path::new(&params.model_dir);
        let engine = ZeroTtsEngine::load(model_dir)?;
        self.engine = Some(engine);
        Ok(())
    }

    fn synthesize(
        &mut self,
        params: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let engine = self.engine.as_mut().ok_or(WorkerError::NotLoaded)?;
        engine.synthesize(params, notifier)
    }

    fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
        let Some(engine) = &self.engine else {
            return Ok(Vec::new());
        };
        Ok(engine.list_voices())
    }

    fn unload(&mut self) {
        self.engine = None;
    }
}

fn main() {
    let mut worker = OnnxWorker::new();
    if let Err(err) = run_stdio_worker(&mut worker) {
        eprintln!("vs-worker-onnx fatal error: {err}");
        std::process::exit(1);
    }
}
