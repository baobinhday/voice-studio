//! Shared dynamic ONNX Runtime environment and session builder helpers.

use std::path::Path;
use std::sync::OnceLock;

use native_worker_rpc::WorkerError;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

/// Initialize (once) the global dynamic ONNX Runtime environment honoring `ORT_DYLIB_PATH`.
pub fn ensure_ort_env() -> Result<&'static Environment, WorkerError> {
    let result = ORT_ENV.get_or_init(|| {
        if let Ok(explicit) = std::env::var("ORT_DYLIB_PATH") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                let path = Path::new(trimmed);
                let builder = ort::init_from(path).map_err(|e| {
                    format!("failed to load onnxruntime from {}: {e}", path.display())
                })?;
                return builder
                    .with_name("vs-worker-onnx")
                    .build()
                    .map_err(|e| format!("failed to build ort environment: {e}"));
            }
        }
        ort::init()
            .with_name("vs-worker-onnx")
            .build()
            .map_err(|e| format!("failed to build ort environment: {e}"))
    });
    match result {
        Ok(env) => Ok(env),
        Err(msg) => Err(WorkerError::Runtime(msg.clone())),
    }
}

/// Compute effective ONNX intra-op threads honoring `VOICE_STUDIO_INTRA_THREADS` override.
#[must_use]
pub fn effective_intra_threads(default_threads: usize, env_override: Option<&str>) -> usize {
    let fallback = default_threads.clamp(1, 32);
    if let Some(raw) = env_override
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && parsed >= 1
    {
        return parsed.clamp(1, 32);
    }
    fallback
}

/// Build an optimized ONNX Runtime session from `model_path`.
pub fn build_session(
    env: &Environment,
    model_path: &Path,
    intra_threads: usize,
) -> Result<Session, WorkerError> {
    let env_override = std::env::var("VOICE_STUDIO_INTRA_THREADS").ok();
    let threads = effective_intra_threads(intra_threads, env_override.as_deref());
    let mut builder = Session::builder(env)
        .map_err(|e| WorkerError::Runtime(format!("failed to create ort session builder: {e}")))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort optimization level: {e}")))?
        .with_intra_threads(threads)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort intra threads: {e}")))?
        .with_inter_threads(1)
        .map_err(|e| WorkerError::Runtime(format!("failed to set ort inter threads: {e}")))?;

    builder.commit_from_file(model_path).map_err(|e| {
        WorkerError::Runtime(format!(
            "failed to load onnx model {}: {e}",
            model_path.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::effective_intra_threads;

    #[test]
    fn effective_intra_threads_honors_valid_override_and_clamps() {
        assert_eq!(effective_intra_threads(8, None), 8);
        assert_eq!(effective_intra_threads(8, Some("")), 8);
        assert_eq!(effective_intra_threads(8, Some("0")), 8);
        assert_eq!(effective_intra_threads(8, Some("bad")), 8);
        assert_eq!(effective_intra_threads(8, Some("2")), 2);
        assert_eq!(effective_intra_threads(4, Some(" 1 ")), 1);
        assert_eq!(effective_intra_threads(8, Some("64")), 32);
        assert_eq!(effective_intra_threads(0, None), 1);
    }
}
