//! Network security middleware: DNS rebinding guard and LAN multi-key Bearer auth.

use std::collections::HashSet;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use rand::RngCore;
use serde_json::json;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::sync::RwLock;

const LOOPBACK_HOSTS: &[&str] = &["127.0.0.1", "localhost", "::1", "[::1]", "testserver"];
/// Allowed `scheme://host` values. Any port is accepted.
const ALLOWED_ORIGINS: &[&str] = &[
    "http://127.0.0.1",
    "http://localhost",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

#[derive(Debug, Default)]
struct SecurityInner {
    lan_mode: bool,
    active_key_hashes: HashSet<String>,
}

/// Thread-safe mutable security state shared between Settings API and middleware.
#[derive(Clone, Default)]
pub struct SecurityState {
    inner: Arc<RwLock<SecurityInner>>,
}

impl SecurityState {
    #[must_use]
    pub fn new(lan_mode: bool, initial_hashes: HashSet<String>) -> Self {
        Self {
            inner: Arc::new(RwLock::new(SecurityInner {
                lan_mode,
                active_key_hashes: initial_hashes,
            })),
        }
    }

    pub async fn lan_mode(&self) -> bool {
        self.inner.read().await.lan_mode
    }

    pub async fn set_lan_mode(&self, enabled: bool) {
        self.inner.write().await.lan_mode = enabled;
    }

    pub async fn active_keys_count(&self) -> usize {
        self.inner.read().await.active_key_hashes.len()
    }

    pub async fn has_active_keys(&self) -> bool {
        !self.inner.read().await.active_key_hashes.is_empty()
    }

    pub async fn add_key_hash(&self, hash: String) {
        self.inner.write().await.active_key_hashes.insert(hash);
    }

    pub async fn remove_key_hash(&self, hash: &str) {
        self.inner.write().await.active_key_hashes.remove(hash);
    }

    pub async fn verify_bearer(&self, raw_key: &str) -> Result<bool, ()> {
        let hashes = self.inner.read().await.active_key_hashes.clone();
        if hashes.is_empty() {
            return Err(());
        }
        let provided = hash_api_key(raw_key);
        let provided_bytes = provided.as_bytes();
        let matched = hashes
            .iter()
            .any(|expected| bool::from(provided_bytes.ct_eq(expected.as_bytes())));
        Ok(matched)
    }
}

/// Hash a raw API key with SHA-256 hex encoding.
#[must_use]
pub fn hash_api_key(raw_key: &str) -> String {
    let digest = Sha256::digest(raw_key.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Generate a high-entropy `vs_...` Bearer API key.
#[must_use]
pub fn generate_api_key() -> String {
    let mut buf = [0_u8; 32];
    rand::rng().fill_bytes(&mut buf);
    format!("vs_{}", URL_SAFE_NO_PAD.encode(buf))
}

fn strip_port(host_header: &str) -> String {
    let value = host_header.trim().to_ascii_lowercase();
    if value.starts_with('[')
        && let Some(end) = value.find(']')
    {
        return value[..=end].to_string();
    }
    value
        .split_once(':')
        .map_or(value.clone(), |(h, _)| h.to_string())
}

/// Return `true` when `ip` is a loopback address.
#[must_use]
pub const fn is_loopback_ip(ip: IpAddr) -> bool {
    ip.is_loopback()
}

/// Return `true` when the request originates from loopback (or lacks `ConnectInfo` in unit tests).
#[must_use]
pub fn is_loopback_request(req: &Request<Body>) -> bool {
    match req.extensions().get::<ConnectInfo<SocketAddr>>() {
        Some(ConnectInfo(addr)) => is_loopback_ip(addr.ip()),
        None => true,
    }
}

fn error_response(status: StatusCode, detail: &str) -> Response {
    (status, Json(json!({ "detail": detail }))).into_response()
}

/// Return `true` when `origin` is an allowed `scheme://host`, optionally followed by a port.
fn is_allowed_origin(origin: &str) -> bool {
    ALLOWED_ORIGINS.iter().any(|allowed| {
        origin.strip_prefix(allowed).is_some_and(|rest| {
            rest.is_empty()
                || rest
                    .strip_prefix(':')
                    .is_some_and(|port| port.parse::<u16>().is_ok())
        })
    })
}

fn validate_origin(headers: &HeaderMap) -> Result<(), Response> {
    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok())
        && !is_allowed_origin(origin)
    {
        return Err(error_response(
            StatusCode::FORBIDDEN,
            "Disallowed Origin header",
        ));
    }
    Ok(())
}

/// Enforce loopback Host/Origin checks or Bearer API key authentication in LAN mode.
pub async fn security_middleware(
    State(security): State<SecurityState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if req.uri().path() == "/health" {
        return next.run(req).await;
    }

    if let Err(resp) = validate_origin(req.headers()) {
        return resp;
    }

    let lan_mode = security.lan_mode().await;
    if !lan_mode {
        let host_raw = req
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("127.0.0.1");
        let host = strip_port(host_raw);
        if !LOOPBACK_HOSTS.contains(&host.as_str()) {
            return error_response(
                StatusCode::FORBIDDEN,
                "Disallowed Host header (DNS rebinding guard)",
            );
        }
        return next.run(req).await;
    }

    if is_loopback_request(&req) {
        return next.run(req).await;
    }

    if !security.has_active_keys().await {
        return error_response(
            StatusCode::FORBIDDEN,
            "LAN mode enabled without configured API key",
        );
    }

    let auth = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(token) = auth
        .strip_prefix("Bearer ")
        .or_else(|| auth.strip_prefix("bearer "))
    else {
        return error_response(StatusCode::UNAUTHORIZED, "Missing Bearer token");
    };

    match security.verify_bearer(token.trim()).await {
        Ok(true) => next.run(req).await,
        Ok(false) => error_response(StatusCode::UNAUTHORIZED, "Invalid API key"),
        Err(()) => error_response(
            StatusCode::FORBIDDEN,
            "LAN mode enabled without configured API key",
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::is_allowed_origin;

    #[test]
    fn origin_host_must_match_exactly() {
        for origin in [
            "http://localhost",
            "http://localhost:5173",
            "http://127.0.0.1:6868",
            "tauri://localhost",
            "http://tauri.localhost",
            "https://tauri.localhost",
        ] {
            assert!(is_allowed_origin(origin), "{origin} should be allowed");
        }
        for origin in [
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "https://tauri.localhost.evil.com:443",
            "http://localhost:80@evil.com",
            "http://localhost:",
            "https://evil.com",
            "null",
        ] {
            assert!(!is_allowed_origin(origin), "{origin} should be rejected");
        }
    }
}
