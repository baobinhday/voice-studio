// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Shared Axum application state.

use std::sync::atomic::AtomicU16;

use tokio::sync::{RwLock, watch};

use crate::config::Settings;
use crate::db::Database;
use crate::events::EventBus;
use crate::hardware::HardwareProfile;
use crate::hf::downloader::DownloadRegistry;
use crate::queue::PriorityJobQueue;
use crate::security::SecurityState;
use crate::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner};

/// Shared state injected into all Axum HTTP route handlers.
pub struct AppState {
    pub settings: RwLock<Settings>,
    pub configured_port: AtomicU16,
    pub security: SecurityState,
    pub hardware: HardwareProfile,
    pub db: Database,
    pub event_bus: EventBus,
    pub queue: PriorityJobQueue,
    pub pool: ModelPool,
    pub provisioner: EnvProvisioner,
    pub runtime_provisioner: RuntimeProvisioner,
    pub downloads: DownloadRegistry,
    pub http_client: reqwest::Client,
    /// Flips to `true` once when the engine starts shutting down.
    pub shutdown: watch::Sender<bool>,
}
