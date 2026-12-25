// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Voice Studio Pro Max Rust Axum Orchestrator (`studio-engine`).

pub mod config;
pub mod db;
pub mod error;
pub mod events;
pub mod hardware;
pub mod hf;
pub mod inference;
pub mod media;
pub mod media_production;
pub mod model_voices;
pub mod pcm_stream;
pub mod queue;
pub mod routes;
pub mod security;
pub mod state;
pub mod uploads;
pub mod workers;

use std::sync::Arc;

use axum::Router;
use axum::extract::DefaultBodyLimit;
use axum::http::{HeaderValue, Method};
use axum::middleware;
use tower_http::cors::{AllowHeaders, CorsLayer};

use crate::security::security_middleware;
use crate::state::AppState;

const ALLOWED_CORS_ORIGINS: &[&str] = &[
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// Build the configured Axum [`Router`] with security and CORS middleware.
pub fn build_router(state: Arc<AppState>) -> Router {
    let origins: Vec<HeaderValue> = ALLOWED_CORS_ORIGINS
        .iter()
        .filter_map(|s| HeaderValue::from_str(s).ok())
        .collect();
    let cors = CorsLayer::new()
        .allow_origin(origins)
        .allow_credentials(true)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers(AllowHeaders::mirror_request());

    let sec_state = state.security.clone();
    Router::new()
        .merge(routes::system::router())
        .merge(routes::settings::router())
        .merge(routes::adapters::router())
        .merge(routes::hf::router())
        .merge(routes::models::router())
        .merge(routes::voices::router())
        .merge(routes::inference::router())
        .merge(routes::openai::router())
        .merge(routes::timeline::router())
        .merge(routes::production::router())
        .merge(routes::music::router())
        .merge(routes::mcp::router())
        .layer(middleware::from_fn_with_state(sec_state, security_middleware))
        .layer(DefaultBodyLimit::max(512 * 1024 * 1024))
        .layer(cors)
        .with_state(state)
}
