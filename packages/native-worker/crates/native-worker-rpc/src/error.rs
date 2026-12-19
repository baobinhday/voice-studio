//! Error types for native JSON-RPC worker execution and audio utilities.

use thiserror::Error;

/// Domain error returned by native worker implementations and RPC transport.
#[derive(Debug, Error)]
pub enum WorkerError {
    /// I/O error while reading/writing pipes or audio files.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization error.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// WAV encoding or decoding error.
    #[error("wav error: {0}")]
    Wav(#[from] hound::Error),

    /// Unknown RPC method requested by orchestrator.
    #[error("unknown rpc method: {0}")]
    UnknownMethod(String),

    /// Invalid or missing RPC request parameters.
    #[error("invalid params: {0}")]
    InvalidParams(String),

    /// Requested operation is not supported by this worker binary.
    #[error("unsupported operation: {0}")]
    Unsupported(String),

    /// Model is not loaded when inference was requested.
    #[error("model is not loaded")]
    NotLoaded,

    /// General inference or runtime failure.
    #[error("{0}")]
    Runtime(String),
}

impl WorkerError {
    /// Return the JSON-RPC 2.0 numeric error code corresponding to this variant.
    #[must_use]
    pub const fn rpc_code(&self) -> i32 {
        match self {
            Self::UnknownMethod(_) => -32601,
            Self::InvalidParams(_) => -32602,
            Self::Json(_) => -32700,
            Self::Io(_) | Self::Wav(_) | Self::Unsupported(_) | Self::NotLoaded | Self::Runtime(_) => {
                -32000
            }
        }
    }
}
