// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! JSON-RPC 2.0 wire types matching `voice_studio_sdk` schemas.

use std::collections::BTreeMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::audio::sample_to_pcm16;

/// Incoming newline-delimited JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, Deserialize)]
pub struct RpcRequest {
    #[allow(dead_code)]
    pub jsonrpc: Option<String>,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

/// Outgoing JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, Serialize)]
pub struct RpcResponse {
    pub jsonrpc: &'static str,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcErrorPayload>,
}

impl RpcResponse {
    /// Build a success response envelope.
    #[must_use]
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: Some(result),
            error: None,
        }
    }

    /// Build an error response envelope.
    #[must_use]
    pub fn err(id: Value, code: i32, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: "2.0",
            id,
            result: None,
            error: Some(RpcErrorPayload {
                code,
                message: message.into(),
            }),
        }
    }
}

/// Error object inside a JSON-RPC 2.0 error response.
#[derive(Debug, Clone, Serialize)]
pub struct RpcErrorPayload {
    pub code: i32,
    pub message: String,
}

/// One-way JSON-RPC 2.0 notification (no `id` field).
#[derive(Debug, Clone, Serialize)]
pub struct RpcNotification {
    pub jsonrpc: &'static str,
    pub method: &'static str,
    pub params: Value,
}

/// Parameters for `load`.
#[derive(Debug, Clone, Deserialize)]
pub struct LoadParams {
    pub model_dir: String,
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default)]
    pub config: BTreeMap<String, Value>,
}

fn default_device() -> String {
    "cpu".to_string()
}

/// Input payload for TTS `synthesize`.
#[derive(Debug, Clone, Deserialize)]
pub struct SynthesisRequest {
    pub text: String,
    pub output_path: String,
    #[serde(default)]
    pub voice_sample_path: Option<String>,
    #[serde(default)]
    pub reference_text: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Ask for `notifications/audio_chunk` while generating. Workers may ignore it.
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub extra_params: BTreeMap<String, Value>,
}

const fn default_speed() -> f32 {
    1.0
}

/// Output metadata returned by TTS `synthesize`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynthesisResult {
    pub audio_path: String,
    pub sample_rate: u32,
    pub duration_sec: f64,
}

/// Input payload for STT `transcribe`.
#[derive(Debug, Clone, Deserialize)]
pub struct TranscriptionRequest {
    pub audio_path: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "default_stt_task")]
    pub task: String,
    #[serde(default)]
    pub extra_params: BTreeMap<String, Value>,
}

fn default_stt_task() -> String {
    "transcribe".to_string()
}

/// Timed segment inside a [`TranscriptionResult`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Output transcription returned by STT `transcribe`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionResult {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(default)]
    pub segments: Vec<TranscriptionSegment>,
}

/// Built-in preset voice metadata returned by `list_voices`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct VoiceInfo {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub is_default: bool,
}

/// Streaming progress payload for `notifications/progress`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProgressNotification {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub stage: String,
    pub progress: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// Streaming audio chunk payload for `notifications/audio_chunk`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioChunkNotification {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub job_id: Option<String>,
    pub seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pcm_b64: Option<String>,
    pub sample_rate: u32,
    pub is_final: bool,
}

impl AudioChunkNotification {
    /// Build a non-final chunk carrying mono little-endian PCM16 inline.
    #[must_use]
    pub fn from_mono_samples(seq: u64, samples: &[f32], sample_rate: u32) -> Self {
        let pcm: Vec<u8> = samples
            .iter()
            .flat_map(|&s| sample_to_pcm16(s).to_le_bytes())
            .collect();
        Self {
            job_id: None,
            seq,
            chunk_path: None,
            pcm_b64: Some(BASE64.encode(pcm)),
            sample_rate,
            is_final: false,
        }
    }
}
