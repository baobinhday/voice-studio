//! Native worker for the q8 GGUF build of VieNeu-TTS v3 Turbo, running on the
//! `vieneu-tts` library (Candle). The ONNX build of the same model runs in `vs-worker-onnx`.

mod voices;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use native_worker_rpc::audio::write_wav_mono_pcm16;
use native_worker_rpc::{
    AudioChunkNotification, LoadParams, NativeWorker, NotificationSender, ProgressNotification,
    SynthesisRequest, SynthesisResult, VoiceInfo, WorkerError, run_stdio_worker,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde_json::Value;
use vieneu_tts::{
    BackendPreference, ProsodyMode, SynthParams, VieNeuEngine, configure_candle_threads,
};

use voices::{VoiceRef, Voices};

const WORKER_NAME: &str = "vs-worker-vieneu";

struct Loaded {
    engine: VieNeuEngine,
    voices: Voices,
}

#[derive(Default)]
struct VieNeuWorker {
    loaded: Option<Loaded>,
}

impl NativeWorker for VieNeuWorker {
    fn load(&mut self, params: &LoadParams) -> Result<(), WorkerError> {
        self.loaded = None;
        let model_dir = Path::new(&params.model_dir);
        self.loaded = Some(Loaded {
            voices: Voices::load(model_dir)?,
            engine: load_engine(model_dir)?,
        });
        Ok(())
    }

    fn synthesize(
        &mut self,
        params: &SynthesisRequest,
        notifier: &mut NotificationSender<'_>,
    ) -> Result<SynthesisResult, WorkerError> {
        let Loaded { engine, voices } = self.loaded.as_mut().ok_or(WorkerError::NotLoaded)?;
        let text = params.text.trim();
        if text.is_empty() {
            return Err(WorkerError::InvalidParams("text is empty".into()));
        }
        let sample_path = params.voice_sample_path.as_deref().filter(|p| !p.trim().is_empty());
        let voice = match sample_path {
            Some(path) => clone_voice(engine, Path::new(path))?,
            None => voices.resolve(requested_voice(params))?,
        };
        let seed = params
            .seed
            .or_else(|| params.extra_params.get("seed").and_then(Value::as_u64));
        let mut rng = seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64);

        notifier.progress(&ProgressNotification {
            job_id: None,
            stage: "synthesizing".to_string(),
            progress: 0.1,
            message: None,
        })?;
        let sample_rate = engine.sample_rate();
        let mut samples = Vec::new();
        let mut seq = 0;
        engine
            .infer_stream_text_with_voice(
                text,
                &voice.speaker_emb,
                Some(&voice.codes),
                None,
                &synth_params(params),
                &mut rng,
                |chunk| {
                    samples.extend_from_slice(chunk);
                    if params.stream {
                        notifier
                            .audio_chunk(&AudioChunkNotification::from_mono_samples(
                                seq,
                                chunk,
                                sample_rate,
                            ))
                            .map_err(|e| e.to_string())?;
                        seq += 1;
                    }
                    Ok(())
                },
            )
            .map_err(WorkerError::Runtime)?;
        if samples.is_empty() {
            return Err(WorkerError::Runtime("no audio was generated for this text".into()));
        }

        let duration_sec =
            write_wav_mono_pcm16(Path::new(&params.output_path), &samples, sample_rate)?;
        Ok(SynthesisResult {
            audio_path: params.output_path.clone(),
            sample_rate,
            duration_sec,
        })
    }

    fn list_voices(&self) -> Result<Vec<VoiceInfo>, WorkerError> {
        Ok(self
            .loaded
            .as_ref()
            .map(|loaded| loaded.voices.infos().to_vec())
            .unwrap_or_default())
    }

    fn unload(&mut self) {
        self.loaded = None;
    }
}

fn load_engine(model_dir: &Path) -> Result<VieNeuEngine, WorkerError> {
    // The library insists on its own voice file, which the model repository does not ship.
    // Voices are passed to it explicitly, so an empty file is enough while it loads.
    let home = env::temp_dir().join(format!("{WORKER_NAME}-{}", std::process::id()));
    fs::create_dir_all(&home)?;
    fs::write(home.join("voices_v3_turbo.json"), r#"{"presets":{}}"#)?;
    let engine = VieNeuEngine::load_with_backend(
        &home,
        model_dir,
        model_dir,
        BackendPreference::Candle,
        0,
        false,
    );
    fs::remove_dir_all(&home)?;
    engine.map_err(WorkerError::Runtime)
}

/// Encode a reference recording. The library caches the result by file content.
fn clone_voice(engine: &mut VieNeuEngine, sample: &Path) -> Result<VoiceRef, WorkerError> {
    let (speaker_emb, codes) = engine
        .prepare_reference(sample, None, false, true)
        .map_err(WorkerError::Runtime)?;
    Ok(VoiceRef {
        speaker_emb,
        codes: codes.unwrap_or_default(),
    })
}

fn requested_voice(params: &SynthesisRequest) -> Option<&str> {
    ["preset_voice_id", "voice_id", "voice"]
        .iter()
        .find_map(|key| params.extra_params.get(*key)?.as_str())
}

fn synth_params(params: &SynthesisRequest) -> SynthParams {
    let number = |key: &str| params.extra_params.get(key).and_then(Value::as_f64);
    let defaults = SynthParams::default();
    SynthParams {
        temperature: number("temperature").map_or(defaults.temperature, |v| v as f32),
        top_k: number("top_k").map_or(defaults.top_k, |v| v as usize),
        top_p: number("top_p").map_or(defaults.top_p, |v| v as f32),
        // Despite its name this also sets the speed of v3 Turbo.
        nano_speed: params.speed,
        // The studio already splits text and places pauses, so keep the delivery neutral.
        prosody_mode: ProsodyMode::Off,
        denoise: false,
        ..defaults
    }
}

/// Tell the library where the engine keeps the Vietnamese pronunciation dictionary.
fn configure_g2p_dictionary() {
    let dict = env::var_os("SEA_G2P_DICT_PATH").map(PathBuf::from).or_else(|| {
        let runtimes = PathBuf::from(env::var_os("VOICE_STUDIO_RUNTIMES_DIR")?);
        Some(runtimes.join("sea-g2p").join("sea_g2p.bin"))
    });
    if let Some(dict) = dict {
        // SAFETY: called at the start of `main`, before any other thread exists.
        unsafe { env::set_var("VIENEU_SEA_G2P_DICT", dict) };
    }
}

fn main() -> ExitCode {
    configure_g2p_dictionary();
    configure_candle_threads(0);
    // Windows gives the main thread only 1 MiB of stack, too little for model loading.
    let worker = std::thread::Builder::new()
        .name(WORKER_NAME.to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| run_stdio_worker(&mut VieNeuWorker::default()));
    match worker.map(std::thread::JoinHandle::join) {
        Ok(Ok(Ok(()))) => ExitCode::SUCCESS,
        Ok(Ok(Err(err))) => fail(&err.to_string()),
        Ok(Err(_)) => fail("worker thread panicked"),
        Err(err) => fail(&err.to_string()),
    }
}

fn fail(reason: &str) -> ExitCode {
    eprintln!("{WORKER_NAME} fatal error: {reason}");
    ExitCode::FAILURE
}
