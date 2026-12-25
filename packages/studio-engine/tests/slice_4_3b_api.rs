// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Integration tests for Phase 4 Slice 4.3B (HF Hub Catalog/Bundles/Search/Inspect/Install/Rescan + MCP).

use std::collections::HashSet;
use std::fs;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;
use std::time::Duration;

use axum::body::Body;
use axum::extract::Path as AxumPath;
use axum::http::{Request, StatusCode, header};
use axum::routing::get;
use axum::{Json, Router};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use studio_engine::build_router;
use studio_engine::config::Settings;
use studio_engine::db::Database;
use studio_engine::events::EventBus;
use studio_engine::hardware::detect_hardware;
use studio_engine::hf::downloader::DownloadRegistry;
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::SecurityState;
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tokio::net::TcpListener;
use tokio::sync::{RwLock, watch};
use tower::ServiceExt;

async fn spawn_mock_hf_hub() -> (String, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/api/models",
            get(|| async {
                Json(json!([
                    {
                        "id": "demo-org/mock-kokoro-tts",
                        "pipeline_tag": "text-to-speech",
                        "downloads": 5000,
                        "likes": 120,
                        "tags": ["text-to-speech", "onnx"]
                    },
                    {
                        "id": "demo-org/unrelated-llm",
                        "pipeline_tag": "text-generation",
                        "downloads": 99999,
                        "likes": 1000,
                        "tags": ["text-generation"]
                    }
                ]))
            }),
        )
        .route(
            "/api/models/{owner}/{repo}",
            get(|AxumPath((owner, repo)): AxumPath<(String, String)>| async move {
                let id = format!("{owner}/{repo}");
                if repo == "remote-code-tts" {
                    Json(json!({
                        "id": id,
                        "sha": "abc123",
                        "pipeline_tag": "text-to-speech",
                        "tags": ["text-to-speech"],
                        "siblings": [
                            { "rfilename": "config.json", "size": 32 },
                            { "rfilename": "modeling_custom.py", "size": 64 },
                            { "rfilename": "model.safetensors", "size": 16 }
                        ]
                    }))
                } else {
                    Json(json!({
                        "id": id,
                        "sha": "deadbeef",
                        "pipeline_tag": "text-to-speech",
                        "tags": ["text-to-speech", "onnx"],
                        "siblings": [
                            { "rfilename": "config.json", "size": 25 },
                            { "rfilename": "model.onnx", "size": 12 }
                        ]
                    }))
                }
            }),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{file}",
            get(
                |AxumPath((_owner, _repo, _rev, file)): AxumPath<(String, String, String, String)>| async move {
                    if file == "config.json" {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "application/json")],
                            r#"{"model_type":"kokoro"}"#.as_bytes().to_vec(),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "application/octet-stream")],
                            b"FAKEONNXDATA".to_vec(),
                        )
                    }
                },
            ),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock hf");
    let addr = listener.local_addr().expect("local addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

async fn make_state(hf_endpoint: String) -> (tempfile::TempDir, Arc<AppState>) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let data_dir = tmp.path().join("data");
    let hf_home = tmp.path().join("hf");
    let mut cfg = Settings::for_dirs(data_dir, hf_home);
    cfg.drivers_dir = tmp.path().join("drivers");
    cfg.hf_endpoint = Some(hf_endpoint);
    fs::create_dir_all(&cfg.drivers_dir).expect("drivers_dir");
    cfg.ensure_dirs().expect("ensure_dirs");

    let db = Database::connect(&cfg.db_path()).await.expect("db");
    db.init_schema().await.expect("schema");
    let event_bus = EventBus::default();
    let queue = PriorityJobQueue::new(event_bus.clone());
    queue.start().await;
    let pool = ModelPool::new(event_bus.clone(), SlotMode::Dual, 300);

    let state = Arc::new(AppState {
        settings: RwLock::new(cfg),
        configured_port: AtomicU16::new(6868),
        security: SecurityState::new(false, HashSet::new()),
        hardware: detect_hardware(),
        db,
        event_bus,
        queue,
        pool,
        provisioner: EnvProvisioner::new(),
        runtime_provisioner: RuntimeProvisioner::new(),
        downloads: DownloadRegistry::default(),
        http_client: reqwest::Client::builder().no_proxy().build().expect("http"),
        shutdown: watch::Sender::new(false),
    });
    (tmp, state)
}

async fn send_json(
    app: &axum::Router,
    method: &str,
    uri: &str,
    payload: Option<Value>,
) -> (StatusCode, Value) {
    let builder = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::HOST, "127.0.0.1:6868");
    let req = if let Some(body) = payload {
        builder
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .expect("req")
    } else {
        builder.body(Body::empty()).expect("req")
    };
    let resp = app.clone().oneshot(req).await.expect("resp");
    let status = resp.status();
    let bytes = resp.into_body().collect().await.expect("bytes").to_bytes();
    let val = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, val)
}

#[tokio::test]
async fn hf_catalog_bundles_search_inspect_install_and_rescan() {
    let (mock_url, mock_handle) = spawn_mock_hf_hub().await;
    let (_tmp, state) = make_state(mock_url).await;
    let hf_home = state.settings.read().await.hf_home.clone();
    let app = build_router(state.clone());

    // 1. Catalog & Bundles
    let (st, catalog) = send_json(&app, "GET", "/api/v1/hf/catalog", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(!catalog["items"].as_array().expect("items").is_empty());

    let (st, bundles) = send_json(&app, "GET", "/api/v1/hf/bundles", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bundles["bundles"]["music_core"]["ready"], false);

    // 2. Search filters out non-audio text-generation model
    let (st, search) = send_json(&app, "GET", "/api/v1/hf/search?task=tts&q=kokoro", None).await;
    assert_eq!(st, StatusCode::OK, "search error: {search}");
    let found = search["items"].as_array().expect("search items");
    assert_eq!(found.len(), 1);
    assert_eq!(found[0]["repo_id"], "demo-org/mock-kokoro-tts");

    // 3. Inspect safe vs remote-code repos
    let (st, safe) = send_json(
        &app,
        "POST",
        "/api/v1/hf/inspect",
        Some(json!({ "repo_id": "demo-org/mock-kokoro-tts" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(safe["security"]["badge"], "verified_safe");
    assert_eq!(safe["recommended_driver"], "kokoro");

    let (st, unsafe_repo) = send_json(
        &app,
        "POST",
        "/api/v1/hf/inspect",
        Some(json!({ "repo_id": "demo-org/remote-code-tts" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(unsafe_repo["security"]["requires_trust_remote_code"], true);

    // 4. Install blocks unapproved trust_remote_code
    let (st, _) = send_json(
        &app,
        "POST",
        "/api/v1/hf/install",
        Some(json!({ "repo_id": "demo-org/remote-code-tts", "trust_remote_code_approved": false })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 5. Install safe model end-to-end against mock HF Hub
    let (st, install_res) = send_json(
        &app,
        "POST",
        "/api/v1/hf/install",
        Some(json!({ "repo_id": "demo-org/mock-kokoro-tts", "include_dependencies": false })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let job_id = install_res["job_id"].as_str().expect("job_id").to_string();

    let mut completed = false;
    for _ in 0..40 {
        if let Some(job) = state.queue.get_job(&job_id).await
            && job.status == "completed"
        {
            completed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(completed, "HF install job did not complete in time");

    let (st, models) = send_json(&app, "GET", "/api/v1/models", None).await;
    assert_eq!(st, StatusCode::OK);
    let list = models["models"].as_array().expect("models");
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["hf_repo_id"], "demo-org/mock-kokoro-tts");
    assert!(list[0]["capabilities"].is_array());
    assert!(list[0]["dependents"].is_object());

    // 6. Downloads endpoint returns empty list after completion
    let (st, dls) = send_json(&app, "GET", "/api/v1/hf/downloads", None).await;
    assert_eq!(st, StatusCode::OK);
    assert!(dls["downloads"].as_array().expect("downloads").is_empty());

    // 7. MCP inspect_hf_model works live
    let (st, mcp_res) = send_json(
        &app,
        "POST",
        "/mcp",
        Some(json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "inspect_hf_model", "arguments": { "repo_id": "demo-org/mock-kokoro-tts" } }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(mcp_res["result"]["isError"], false);
    assert_eq!(
        mcp_res["result"]["structuredContent"]["recommended_driver"],
        "kokoro"
    );

    // 8. Rescan discovers a local HF cache snapshot & prunes stale DB row
    state
        .db
        .insert_model(
            "stale/missing-model",
            "main",
            "tts",
            "kokoro",
            "/nonexistent/path",
            100,
            "ready",
        )
        .await
        .expect("insert stale");
    let local_snap = hf_home.join("hub/models--zeroweight-ai--ZeroTTS/snapshots/rev1");
    fs::create_dir_all(&local_snap).expect("mkdir snap");
    fs::write(local_snap.join("model.onnx"), b"ONNX").expect("write onnx");

    let (st, rescan) = send_json(&app, "POST", "/api/v1/hf/rescan", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(rescan["pruned"].as_array().expect("pruned").len(), 1);
    assert_eq!(rescan["discovered"].as_array().expect("discovered").len(), 1);
    assert_eq!(
        rescan["discovered"][0]["hf_repo_id"],
        "zeroweight-ai/ZeroTTS"
    );

    mock_handle.abort();
}
