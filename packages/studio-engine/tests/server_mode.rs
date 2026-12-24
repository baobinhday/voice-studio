//! Integration tests for server mode, remote access rules and dubbing video uploads.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Method, Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use studio_engine::build_router;
use studio_engine::config::Settings;
use studio_engine::db::Database;
use studio_engine::events::EventBus;
use studio_engine::hardware::detect_hardware;
use studio_engine::hf::downloader::DownloadRegistry;
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::{SecurityState, hash_api_key};
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tokio::sync::{RwLock, watch};
use tower::ServiceExt;

const KEY: &str = "vs_test_key";

struct TestServer {
    _tmp: tempfile::TempDir,
    state: Arc<AppState>,
    app: Router,
}

impl TestServer {
    async fn new(server_mode: bool) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = Settings::for_dirs(tmp.path().join("data"), tmp.path().join("hf"));
        cfg.server_mode = server_mode;
        cfg.lan_mode = true;
        cfg.api_key_hash = Some(hash_api_key(KEY));
        cfg.enforce_server_mode().unwrap();
        cfg.ensure_dirs().unwrap();
        let db = Database::connect(&cfg.db_path()).await.unwrap();
        db.init_schema().await.unwrap();
        let event_bus = EventBus::default();
        let state = Arc::new(AppState {
            settings: RwLock::new(cfg),
            configured_port: AtomicU16::new(6868),
            security: SecurityState::new(true, HashSet::from([hash_api_key(KEY)])),
            hardware: detect_hardware(),
            db,
            queue: PriorityJobQueue::new(event_bus.clone()),
            pool: ModelPool::new(event_bus.clone(), SlotMode::Dual, 300),
            event_bus,
            provisioner: EnvProvisioner::new(),
            runtime_provisioner: RuntimeProvisioner::new(),
            downloads: DownloadRegistry::default(),
            http_client: reqwest::Client::new(),
            shutdown: watch::Sender::new(false),
        });
        let app = build_router(state.clone());
        Self {
            _tmp: tmp,
            state,
            app,
        }
    }

    /// Send a request as an authenticated client on another machine.
    async fn send(&self, method: Method, path: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::builder()
            .method(method)
            .uri(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        self.send_raw(req, true).await
    }

    async fn upload(&self, field: &str, filename: &str, auth: bool) -> (StatusCode, Value) {
        let body = format!(
            "--XX\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n\r\nVIDEO\r\n--XX--\r\n"
        );
        let req = Request::post("/api/v1/dubbing/video")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=XX")
            .body(Body::from(body))
            .unwrap();
        self.send_raw(req, auth).await
    }

    async fn send_raw(&self, mut req: Request<Body>, auth: bool) -> (StatusCode, Value) {
        let remote = SocketAddr::from(([172, 18, 0, 3], 45678));
        req.extensions_mut().insert(ConnectInfo(remote));
        if auth {
            let value = format!("Bearer {KEY}").parse().unwrap();
            req.headers_mut().insert(header::AUTHORIZATION, value);
        }
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap())
    }
}

#[tokio::test]
async fn server_mode_locks_network_settings_but_not_others() {
    let srv = TestServer::new(true).await;
    let path = "/api/v1/settings";

    let (status, settings) = srv.send(Method::GET, path, json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["server_mode"], true);
    assert_eq!(settings["lan_url"], Value::Null);

    for locked in [
        json!({ "lan_mode": false }),
        json!({ "port": 7000 }),
        json!({ "hf_home": "/tmp/elsewhere" }),
        json!({ "idle_unload_sec": 60, "lan_mode": true }),
    ] {
        let (status, _) = srv.send(Method::PATCH, path, locked.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{locked}");
    }

    let (status, settings) = srv
        .send(Method::PATCH, path, json!({ "idle_unload_sec": 60 }))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(settings["idle_unload_sec"], 60);
    assert_eq!(settings["lan_mode"], true);
}

#[tokio::test]
async fn server_mode_keeps_lan_auth_after_last_user_key_is_revoked() {
    let srv = TestServer::new(true).await;
    let (_, key) = srv
        .send(Method::POST, "/api/v1/api-keys", json!({ "name": "cli" }))
        .await;
    let path = format!("/api/v1/api-keys/{}", key["id"].as_str().unwrap());
    let (status, revoked) = srv.send(Method::DELETE, &path, json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(revoked["lan_auto_disabled"], false);
    assert!(srv.state.security.lan_mode().await);
}

#[tokio::test]
async fn remote_maintenance_routes_open_only_in_server_mode() {
    let clear = "/api/v1/system/clear-outputs";
    let diagnostics = "/api/v1/system/diagnostics";
    for (server_mode, expected) in [(true, StatusCode::OK), (false, StatusCode::FORBIDDEN)] {
        let srv = TestServer::new(server_mode).await;
        assert_eq!(srv.send(Method::POST, clear, json!({})).await.0, expected);
        assert_eq!(
            srv.send(Method::GET, diagnostics, json!({})).await.0,
            expected
        );
        let (status, _) = srv
            .send(Method::POST, "/api/v1/system/shutdown", json!({}))
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN);
    }
}

#[tokio::test]
async fn video_upload_validates_auth_field_and_extension() {
    let srv = TestServer::new(true).await;
    let uploads = srv.state.settings.read().await.uploads_dir();

    assert_eq!(
        srv.upload("file", "a.mp4", false).await.0,
        StatusCode::UNAUTHORIZED
    );
    for (field, name) in [("file", "a.exe"), ("file", "noext"), ("other", "a.mp4")] {
        let (status, _) = srv.upload(field, name, true).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{field}/{name}");
    }
    assert!(!uploads.exists());

    let (status, body) = srv.upload("file", "../../My Clip.MP4", true).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["name"], "My Clip.MP4");
    assert_eq!(body["size"], 5);
    let id = body["video_upload_id"].as_str().unwrap();
    assert!(id.ends_with(".mp4") && !id.contains("Clip"));
    assert_eq!(std::fs::read(uploads.join(id)).unwrap(), b"VIDEO");

    // Clearing outputs must not remove a video that is waiting to be dubbed.
    srv.send(Method::POST, "/api/v1/system/clear-outputs", json!({}))
        .await;
    assert!(uploads.join(id).exists());
}

#[tokio::test]
async fn transcription_accepts_only_known_uploads() {
    let srv = TestServer::new(true).await;
    let (_, body) = srv.upload("file", "a.mp4", true).await;
    let id = body["video_upload_id"].as_str().unwrap();
    let field = |name: &str, value: &str| {
        format!("--XX\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
    };
    let file =
        "--XX\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF\r\n";

    let cases = [
        (field("video_upload_id", "../studio.db"), "Upload it again"),
        (field("video_upload_id", "gone.mp4"), "Upload it again"),
        (field("video_upload_id", id) + file, "not both"),
        // A known upload gets past validation and stops at the missing model.
        (field("video_upload_id", id), "model"),
    ];
    for (form, expected) in cases {
        let req = Request::post("/api/v1/stt/transcribe")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=XX")
            .body(Body::from(format!("{form}--XX--\r\n")))
            .unwrap();
        let (status, body) = srv.send_raw(req, true).await;
        assert!(status.is_client_error(), "{status} {body}");
        assert!(body.to_string().contains(expected), "{expected}: {body}");
    }
}

#[tokio::test]
async fn dubbing_rejects_unsafe_or_ambiguous_video_sources() {
    let srv = TestServer::new(true).await;
    let (_, body) = srv.upload("file", "a.mp4", true).await;
    let id = body["video_upload_id"].as_str().unwrap();

    for (source, expected) in [
        (
            json!({ "video_path": "/etc/passwd" }),
            StatusCode::FORBIDDEN,
        ),
        (
            json!({ "video_upload_id": "../studio.db" }),
            StatusCode::NOT_FOUND,
        ),
        (
            json!({ "video_upload_id": "gone.mp4" }),
            StatusCode::NOT_FOUND,
        ),
        (
            json!({ "video_upload_id": id, "video_path": "/a.mp4" }),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let (status, _) = srv
            .send(Method::POST, "/api/v1/dubbing/srt", source.clone())
            .await;
        assert_eq!(status, expected, "{source}");
    }
}

#[tokio::test]
async fn open_event_stream_ends_on_shutdown() {
    let srv = TestServer::new(true).await;
    let req = Request::get("/api/v1/events")
        .header(header::HOST, "localhost")
        .body(Body::empty())
        .unwrap();
    let resp = srv.app.clone().oneshot(req).await.unwrap();
    let mut body = Box::pin(resp.into_body().collect());

    let wait = Duration::from_millis(200);
    assert!(tokio::time::timeout(wait, &mut body).await.is_err());
    srv.state.shutdown.send_replace(true);
    let bytes = tokio::time::timeout(Duration::from_secs(2), body)
        .await
        .expect("stream must end")
        .unwrap()
        .to_bytes();
    assert!(String::from_utf8_lossy(&bytes).contains("event: connected"));
}
