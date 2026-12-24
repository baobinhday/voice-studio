//! Specialized Rust native worker binary for ONNX TTS engines (`VieNeu-TTS v3 Turbo`, `ZeroTTS`, `Paradee-8M`, `Kokoro-ONNX`, `Supertonic 3`).

mod kaldi_fbank;
mod kittentts;
mod kokoro;
mod npy;
mod ort_util;
mod paradee;
mod supertonic;
mod vieneu_v3;
mod zerotts;

use std::path::Path;

use native_worker_rpc::{
    LoadParams, NativeWorker, NotificationSender, SynthesisRequest, SynthesisResult, VoiceInfo,
    WorkerError, run_stdio_worker,
};

use kittentts::{KittenTtsEngine, is_kittentts_model_dir};
use kokoro::{KokoroEngine, is_kokoro_model_dir};
use paradee::{ParadeeEngine, is_paradee_model_dir};
use supertonic::{SupertonicEngine, is_supertonic_model_dir};
use vieneu_v3::{VieNeuV3Engine, is_vieneu_v3_model_dir};
use zerotts::ZeroTtsEngine;

enum OnnxEngine {
    VieNeuV3(Box<VieNeuV3Engine>),
    Supertonic(Box<SupertonicEngine>),
    ZeroTts(Box<ZeroTtsEngine>),
    KittenTts(KittenTtsEngine),
    Paradee(ParadeeEngine),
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
        let loaded = if is_vieneu_v3_model_dir(model_dir) {
            OnnxEngine::VieNeuV3(Box::new(VieNeuV3Engine::load(model_dir, &params.config)?))
        } else if is_supertonic_model_dir(model_dir) {
            OnnxEngine::Supertonic(Box::new(SupertonicEngine::load(model_dir)?))
        } else if is_kittentts_model_dir(model_dir) {
            OnnxEngine::KittenTts(KittenTtsEngine::load(model_dir)?)
        } else if is_paradee_model_dir(model_dir) {
            OnnxEngine::Paradee(ParadeeEngine::load(model_dir)?)
        } else if is_kokoro_model_dir(model_dir) {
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
            Some(OnnxEngine::VieNeuV3(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::Supertonic(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::ZeroTts(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::KittenTts(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::Paradee(engine)) => engine.synthesize(params, notifier),
            Some(OnnxEngine::Kokoro(engine)) => engine.synthesize(params, notifier),
            None => Err(WorkerError::NotLoaded),
        }
    }

    fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
        match &self.engine {
            Some(OnnxEngine::VieNeuV3(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::Supertonic(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::ZeroTts(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::KittenTts(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::Paradee(engine)) => Ok(engine.list_voices()),
            Some(OnnxEngine::Kokoro(engine)) => Ok(engine.list_voices()),
            None => Ok(Vec::new()),
        }
    }

    fn unload(&mut self) {
        self.engine = None;
    }
}

fn main() {
    // Windows MSVC defaults to a 1 MiB main-thread stack, which can silently overflow
    // during ORT Level3 graph optimization; run the worker on an explicit 8 MiB stack.
    let handle = std::thread::Builder::new()
        .name("vs-worker-onnx".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let mut worker = OnnxWorker::new();
            if let Err(err) = run_stdio_worker(&mut worker) {
                eprintln!("vs-worker-onnx fatal error: {err}");
                std::process::exit(1);
            }
        });
    match handle {
        Ok(join) => {
            if join.join().is_err() {
                eprintln!("vs-worker-onnx fatal error: worker thread panicked");
                std::process::exit(1);
            }
        }
        Err(err) => {
            eprintln!("vs-worker-onnx fatal error: failed to spawn worker thread: {err}");
            std::process::exit(1);
        }
    }
}
