//! Isolated native Rust and Python worker supervision, runtime lookup, and LRU ModelPool.

pub mod pool;
pub mod process;
pub mod runtimes;

pub use pool::{LoadedSlot, ModelPool, SlotMode};
pub use process::{NotificationCallback, WorkerProcess};
pub use runtimes::{
    ModelFormat, build_sanitized_env, detect_local_model_format,
    is_format_compatible_with_native_binary, resolve_espeak_ng_dylib, resolve_native_binary,
    resolve_ort_dylib, verify_file_sha256,
};
