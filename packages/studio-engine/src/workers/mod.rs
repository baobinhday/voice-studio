// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Isolated native Rust and Python worker supervision, runtime lookup, and LRU ModelPool.

pub mod drivers;
pub mod pool;
pub mod process;
pub mod runtime_downloader;
pub mod runtimes;

pub use drivers::{
    AdapterManifest, DriverCapabilities, DriverSpec, EnvProvisioner, env_provision_marker_value,
    evaluate_driver_host_status, load_driver_registry, resolve_effective_native_binary_name,
    resolve_native_binary_for_driver, resolve_uv_binary,
};
pub use pool::{AcquireRequest, LoadedSlot, ModelPool, SlotMode};
pub use process::{NotificationCallback, WorkerProcess};
pub use runtime_downloader::RuntimeProvisioner;
pub use runtimes::{
    ModelFormat, NativeRuntimeNeeds, build_sanitized_env, detect_local_model_format,
    is_format_compatible_with_native_binary, is_vieneu_v3_onnx_dir, is_vieneu_v3_q8_dir, resolve_espeak_ng_dylib,
    resolve_moss_codec_dir, resolve_native_binary, resolve_ort_dylib, resolve_sea_g2p_runtime,
    verify_file_sha256,
};
