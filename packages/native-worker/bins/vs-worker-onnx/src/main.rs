//! Specialized Rust native worker binary for ONNX TTS engines (`ZeroTTS`, `Kokoro-ONNX`).

mod kokoro;
mod npy;
mod ort_util;
mod zerotts;

use std::path::Path;

use native_worker_rpc::{
    LoadParams, NativeWorker, NotificationSender, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError, run_stdio_worker,
};

use kokoro::{KokoroEngine, is_kokoro_model_dir};
use zerotts::ZeroTtsEngine;

enum OnnxEngine {
    ZeroTts(Box<ZeroTtsEngine>),
    Kokoro(KokoroEngine),
}

struct OnnxWorker {
    engine: Option<OnnxEngine>,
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
        let loaded = if is_kokoro_model_dir(model_dir) {
            OnnxEngine::Kokoro(KokoroEngine::load(model_dir)?)
        } else {
            OnnxEngine::ZeroTts(Box::new(ZeroTtsEngine::load(model_dir)?))
        };
        self.engine = Some(loaded);
        Ok(())
    }

    fn synthesize(
        &mut self,
        params: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        match self.engine.as_mut() {
            Some(OnnxEngine::ZeroTts(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::Kokoro(engine)) => engine.synthesize(params, notifier),
            None => Err(WorkerError::NotLoaded),
        }
    }

    fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
        match &self.engine {
            Some(OnnxEngine::ZeroTts(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::Kokoro(engine)) => Ok(engine.list_voices()),
            None => Ok(Vec::new()),
        }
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
