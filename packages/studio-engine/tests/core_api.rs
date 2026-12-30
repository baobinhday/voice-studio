// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Integration tests for Phase 4 Slice 4.1 (`studio-engine` Rust Axum foundation).

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;
use std::time::Duration;

use axum::body::Body;
use axum::extract::ConnectInfo;
use axum::http::{Request, StatusCode, header};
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
use studio_engine::workers::{
    EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode, WorkerProcess, build_sanitized_env,
};
use tokio::sync::{Mutex, Notify, RwLock, watch};
use tower::ServiceExt;

async fn make_test_state() -> (tempfile::TempDir, Arc<AppState>) {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = Settings::for_dirs(tmp.path().join("data"), tmp.path().join("hf"));
    let repo_drivers = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../services/engine/drivers");
    if repo_drivers.is_dir() {
        cfg.drivers_dir = repo_drivers;
    }
    cfg.ensure_dirs().unwrap();
    let db = Database::connect(&cfg.db_path()).await.unwrap();
    db.init_schema().await.unwrap();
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
        http_client: reqwest::Client::new(),
        shutdown: watch::Sender::new(false),
    });
    (tmp, state)
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn sqlite_creates_all_12_studio_tables() {
    let (_tmp, state) = make_test_state().await;
    let tables = state.db.list_tables().await.unwrap();
    let expected = vec![
        "adapters",
        "api_keys",
        "generations",
        "jobs",
        "models",
        "music_tracks",
        "projects",
        "settings",
        "timeline_clips",
        "timeline_tracks",
        "voice_profiles",
        "voice_samples",
    ];
    assert_eq!(tables, expected);
    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn health_system_status_and_storage_routes_match_contract() {
    let (_tmp, state) = make_test_state().await;
    let app = build_router(state.clone());

    let health = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    let h_json = read_json(health).await;
    assert_eq!(h_json["status"], "ok");
    assert_eq!(h_json["service"], "voice-studio-engine");

    let status = app
        .clone()
        .oneshot(
            Request::get("/api/v1/system/status")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(status.status(), StatusCode::OK);
    let s_json = read_json(status).await;
    assert!(s_json["memory"]["app_rss_bytes"].as_u64().unwrap() > 0);
    assert!(s_json["pool"]["slots"].is_object());
    assert!(s_json["hardware"]["accelerators"].is_array());
    assert!(s_json["stats"]["installed_models_count"].is_i64());
    assert!(s_json["stats"]["total_generations"].is_i64());

    let storage = app
        .clone()
        .oneshot(
            Request::get("/api/v1/system/storage")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(storage.status(), StatusCode::OK);
    let st_json = read_json(storage).await;
    assert!(st_json["total_bytes"].is_u64());
    assert!(st_json.get("envs").is_some());
    assert!(st_json.get("ffmpeg_available").is_some());

    let tray_storage = app
        .oneshot(
            Request::get("/api/v1/system/storage?scope=tray")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(tray_storage.status(), StatusCode::OK);
    let tst_json = read_json(tray_storage).await;
    assert!(tst_json["hf_home"].is_object());
    assert!(tst_json["outputs"].is_object());
    assert!(tst_json["total_bytes"].is_u64());
    assert!(tst_json.get("disk").is_some());
    assert!(tst_json.get("envs").is_none());
    assert!(tst_json.get("uv_cache").is_none());
    assert!(tst_json.get("runtimes").is_none());
    assert!(tst_json.get("voices").is_none());
    assert!(tst_json.get("data_dir").is_none());
    assert!(tst_json.get("ffmpeg_available").is_none());

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn security_guards_host_origin_and_lan_bearer_lifecycle() {
    let (_tmp, state) = make_test_state().await;
    let app = build_router(state.clone());

    // DNS rebinding guard blocks untrusted Host header
    let bad_host = app
        .clone()
        .oneshot(
            Request::get("/api/v1/settings")
                .header(header::HOST, "evil.example.com")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_host.status(), StatusCode::FORBIDDEN);

    // Origin guard blocks untrusted Origin header
    let bad_origin = app
        .clone()
        .oneshot(
            Request::get("/api/v1/settings")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::ORIGIN, "https://evil.example.com")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_origin.status(), StatusCode::FORBIDDEN);

    // Cannot enable LAN mode without an active API key
    let lan_no_key = app
        .clone()
        .oneshot(
            Request::patch("/api/v1/settings")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "lan_mode": true }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lan_no_key.status(), StatusCode::BAD_REQUEST);

    // Create an API key and enable LAN mode
    let created = app
        .clone()
        .oneshot(
            Request::post("/api/v1/api-keys")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "Phone" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(created.status(), StatusCode::OK);
    let key_json = read_json(created).await;
    let key_id = key_json["id"].as_str().unwrap().to_string();
    let raw_key = key_json["api_key"].as_str().unwrap().to_string();

    let lan_on = app
        .clone()
        .oneshot(
            Request::patch("/api/v1/settings")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "lan_mode": true }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(lan_on.status(), StatusCode::OK);

    // Non-loopback without Bearer -> 401
    let mut remote_no_auth = Request::get("/api/v1/settings")
        .header(header::HOST, "192.168.1.10:6868")
        .body(Body::empty())
        .unwrap();
    remote_no_auth
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([192, 168, 1, 50], 45678))));
    let r1 = app.clone().oneshot(remote_no_auth).await.unwrap();
    assert_eq!(r1.status(), StatusCode::UNAUTHORIZED);

    // Non-loopback with valid Bearer -> 200
    let mut remote_auth = Request::get("/api/v1/settings")
        .header(header::HOST, "192.168.1.10:6868")
        .header(header::AUTHORIZATION, format!("Bearer {raw_key}"))
        .body(Body::empty())
        .unwrap();
    remote_auth
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([192, 168, 1, 50], 45678))));
    let r2 = app.clone().oneshot(remote_auth).await.unwrap();
    assert_eq!(r2.status(), StatusCode::OK);

    // Revoking the last key auto-disables LAN mode
    let revoked = app
        .oneshot(
            Request::delete(format!("/api/v1/api-keys/{key_id}"))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(revoked.status(), StatusCode::OK);
    let rev_json = read_json(revoked).await;
    assert_eq!(rev_json["revoked"], true);
    assert_eq!(rev_json["lan_auto_disabled"], true);
    assert_eq!(rev_json["lan_mode"], false);

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn priority_queue_runs_p0_before_p2_and_emits_sse_events() {
    let (_tmp, state) = make_test_state().await;
    let mut rx = state.event_bus.subscribe();
    let order = Arc::new(Mutex::new(Vec::new()));

    let o_block = order.clone();
    let started = Arc::new(Notify::new());
    let started_tx = started.clone();
    let (_j_block, r_block) = state
        .queue
        .submit("blocker", 1, json!({}), move || async move {
            started_tx.notify_one();
            tokio::time::sleep(Duration::from_millis(80)).await;
            o_block.lock().await.push("blocker");
            Ok(json!({"ok": true}))
        })
        .await;
    started.notified().await;

    let o_p2 = order.clone();
    let (_j_p2, r_p2) = state
        .queue
        .submit("batch", 2, json!({}), move || async move {
            o_p2.lock().await.push("p2");
            Ok(json!({"ok": true}))
        })
        .await;

    let o_p0 = order.clone();
    let (_j_p0, r_p0) = state
        .queue
        .submit("dictation", 0, json!({}), move || async move {
            o_p0.lock().await.push("p0");
            Ok(json!({"ok": true}))
        })
        .await;

    let _ = r_block.await.unwrap();
    let _ = r_p0.await.unwrap();
    let _ = r_p2.await.unwrap();
    assert_eq!(*order.lock().await, vec!["blocker", "p0", "p2"]);

    let ev = tokio::time::timeout(Duration::from_secs(1), rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(ev.event_type, "job.status");

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn worker_process_speaks_json_rpc_to_native_binary() {
    let exe = if cfg!(windows) {
        "vs-worker-whisper.exe"
    } else {
        "vs-worker-whisper"
    };
    let bin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../native-worker/target/release")
        .join(exe);
    if !bin.is_file() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let cfg = Settings::for_dirs(tmp.path().join("data"), tmp.path().join("hf"));
    let worker = WorkerProcess::native(bin, build_sanitized_env(&cfg));
    worker.start().await.unwrap();
    assert!(worker.is_alive().await);
    assert!(worker.rss_bytes().await > 0);
    let pong = worker
        .call("ping", json!({}), Duration::from_secs(5), None)
        .await
        .unwrap();
    assert_eq!(pong["status"], "ok");
    worker.terminate().await;
    assert!(!worker.is_alive().await);
}

#[tokio::test]
async fn rest_and_mcp_expose_supported_expression_tags() {
    let (_tmp, state) = make_test_state().await;
    let app = build_router(state.clone());

    state
        .db
        .insert_model(
            "ResembleAI/chatterbox-turbo",
            "main",
            "tts",
            "chatterbox",
            "/tmp/fake-cb-turbo",
            1024,
            "ready",
        )
        .await
        .unwrap();
    state
        .db
        .insert_model(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "main",
            "tts",
            "qwen3-tts",
            "/tmp/fake-qwen3-cv",
            1024,
            "ready",
        )
        .await
        .unwrap();

    // 1. GET /api/v1/models includes supported_tags.
    let models_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/models")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json = read_json(models_resp).await;
    let models_arr = models_json["models"].as_array().unwrap();
    let cb = models_arr
        .iter()
        .find(|m| m["hf_repo_id"] == "ResembleAI/chatterbox-turbo")
        .unwrap();
    assert_eq!(cb["supported_tags"]["sounds"].as_array().unwrap().len(), 9);
    assert_eq!(cb["supported_tags"]["delivery"].as_array().unwrap().len(), 0);

    // 2. GET /api/v1/tts/tags returns canonical catalog and filtered model list.
    let tags_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/tts/tags?model_id=Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(tags_resp.status(), StatusCode::OK);
    let tags_json = read_json(tags_resp).await;
    assert_eq!(tags_json["canonical"]["sounds"].as_array().unwrap().len(), 9);
    assert_eq!(tags_json["canonical"]["delivery"].as_array().unwrap().len(), 10);
    let filtered_models = tags_json["models"].as_array().unwrap();
    assert_eq!(filtered_models.len(), 1);
    assert_eq!(
        filtered_models[0]["supported_tags"]["delivery"]
            .as_array()
            .unwrap()
            .len(),
        10
    );

    // 3. MCP list_expression_tags and list_models expose supported_tags.
    let mcp_call = app
        .clone()
        .oneshot(
            Request::post("/mcp")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {
                            "name": "list_expression_tags",
                            "arguments": {}
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_call.status(), StatusCode::OK);
    let mcp_json = read_json(mcp_call).await;
    let text_payload = mcp_json["result"]["content"][0]["text"].as_str().unwrap();
    let parsed: Value = serde_json::from_str(text_payload).unwrap();
    assert_eq!(parsed["canonical"]["sounds"].as_array().unwrap().len(), 9);
    assert_eq!(parsed["canonical"]["delivery"].as_array().unwrap().len(), 10);
    assert_eq!(parsed["models"].as_array().unwrap().len(), 2);

    let mcp_models = app
        .oneshot(
            Request::post("/mcp")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "list_models",
                            "arguments": {}
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_models.status(), StatusCode::OK);
    let mm_json = read_json(mcp_models).await;
    let mm_text = mm_json["result"]["content"][0]["text"].as_str().unwrap();
    let mm_parsed: Value = serde_json::from_str(mm_text).unwrap();
    assert!(mm_parsed["models"][0]["supported_tags"].is_object());

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn hf_catalog_includes_new_models_and_supports_usage_and_ram_sorting() {
    unsafe {
        std::env::set_var("VOICE_STUDIO_DISABLE_HF_METRICS", "1");
    }
    let (_tmp, state) = make_test_state().await;
    let app = build_router(state.clone());

    let lux = state
        .db
        .insert_model(
            "YatharthS/LuxTTS",
            "main",
            "tts",
            "luxtts",
            "/tmp/fake-luxtts",
            1024,
            "ready",
        )
        .await
        .unwrap();
    state
        .db
        .insert_generation(Some(&lux.id), None, "one", "/tmp/1.wav", 24000, 1.0, "{}")
        .await
        .unwrap();
    state
        .db
        .insert_generation(Some(&lux.id), None, "two", "/tmp/2.wav", 24000, 1.0, "{}")
        .await
        .unwrap();

    let usage_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/hf/catalog?smooth_only=false&sort=usage")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(usage_resp.status(), StatusCode::OK);
    let usage_json = read_json(usage_resp).await;
    let items = usage_json["items"].as_array().unwrap();
    for expected in [
        "ResembleAI/chatterbox-turbo",
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "YatharthS/LuxTTS",
    ] {
        assert!(
            items.iter().any(|it| it["repo_id"] == expected),
            "missing catalog item {expected}"
        );
    }
    assert_eq!(items[0]["repo_id"], "YatharthS/LuxTTS");
    assert_eq!(items[0]["usage_count"], 2);
    assert_eq!(items[0]["featured"], true);

    let ram_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/hf/catalog?smooth_only=false&sort=ram")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ram_resp.status(), StatusCode::OK);
    let ram_json = read_json(ram_resp).await;
    let ram_items = ram_json["items"].as_array().unwrap();
    for pair in ram_items.windows(2) {
        let a = pair[0]["estimated_ram_bytes"].as_u64().unwrap();
        let b = pair[1]["estimated_ram_bytes"].as_u64().unwrap();
        assert!(a <= b, "expected RAM ascending, got {a} > {b}");
    }

    // Verify /api/v1/models exposes native_supported and native_runtime accurately.
    state
        .db
        .insert_model(
            "onnx-community/Kokoro-82M-v1.0-ONNX",
            "main",
            "tts",
            "kokoro",
            "/tmp/nonexistent-kokoro-onnx",
            1024,
            "ready",
        )
        .await
        .unwrap();
    let models_resp = app
        .oneshot(
            Request::get("/api/v1/models")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json = read_json(models_resp).await;
    let models_arr = models_json["models"].as_array().unwrap();
    let kokoro_m = models_arr
        .iter()
        .find(|m| m["hf_repo_id"] == "onnx-community/Kokoro-82M-v1.0-ONNX")
        .unwrap();
    assert_eq!(kokoro_m["native_supported"], true);
    assert_eq!(kokoro_m["native_runtime"], "onnx");
    let lux_m = models_arr
        .iter()
        .find(|m| m["hf_repo_id"] == "YatharthS/LuxTTS")
        .unwrap();
    assert_eq!(lux_m["native_supported"], false);
    assert!(lux_m["native_runtime"].is_null());

    unsafe {
        std::env::remove_var("VOICE_STUDIO_DISABLE_HF_METRICS");
    }
    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn rest_and_mcp_expose_voice_metadata_and_capabilities() {
    let (dir, state) = make_test_state().await;
    let app = build_router(state.clone());

    let kokoro_dir = dir.path().join("kokoro");
    std::fs::create_dir_all(kokoro_dir.join("voices")).unwrap();
    std::fs::write(kokoro_dir.join("voices").join("af_heart.safetensors"), b"pt").unwrap();

    let qwen_dir = dir.path().join("qwen_cv");
    std::fs::create_dir_all(&qwen_dir).unwrap();

    state
        .db
        .insert_model(
            "mlx-community/Kokoro-82M-bf16",
            "main",
            "tts",
            "mlx-audio",
            &kokoro_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();
    state
        .db
        .insert_model(
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
            "main",
            "tts",
            "qwen3-tts",
            &qwen_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();

    // 1. GET /api/v1/voices exposes enriched metadata + supported_tags + expression_support.
    let voices_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/voices")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(voices_resp.status(), StatusCode::OK);
    let voices_json = read_json(voices_resp).await;
    let voices_arr = voices_json["voices"].as_array().unwrap();
    let heart = voices_arr
        .iter()
        .find(|v| v["preset_voice_id"] == "af_heart")
        .unwrap();
    assert_eq!(heart["name"], "Heart");
    assert_eq!(heart["gender"], "female");
    assert_eq!(heart["accent"], "us");
    assert_eq!(heart["supported_tags"]["syntax"], "pause_only");
    assert_eq!(heart["expression_support"]["supports_emotion_tone"], false);

    let vivian = voices_arr
        .iter()
        .find(|v| v["preset_voice_id"] == "Vivian")
        .unwrap();
    assert_eq!(
        vivian["supported_tags"]["delivery"].as_array().unwrap().len(),
        10
    );
    assert_eq!(vivian["expression_support"]["supports_emotion_tone"], true);

    // 2. GET /v1/audio/voices returns the same enriched metadata.
    let oai_resp = app
        .clone()
        .oneshot(
            Request::get("/v1/audio/voices")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oai_resp.status(), StatusCode::OK);
    let oai_json = read_json(oai_resp).await;
    let oai_heart = oai_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["preset_voice_id"] == "af_heart")
        .unwrap();
    assert_eq!(oai_heart["supported_tags"]["syntax"], "pause_only");
    assert_eq!(
        oai_heart["expression_support"]["supports_emotion_tone"],
        false
    );

    // 3. GET /api/v1/voices/{voice_id} resolves by display name and preset_voice_id.
    let by_name = app
        .clone()
        .oneshot(
            Request::get("/api/v1/voices/Heart")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(by_name.status(), StatusCode::OK);
    let by_name_json = read_json(by_name).await;
    assert_eq!(by_name_json["voice"]["preset_voice_id"], "af_heart");
    assert!(by_name_json["usage_hint"].is_string());

    let by_pid = app
        .clone()
        .oneshot(
            Request::get("/api/v1/voices/Vivian")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(by_pid.status(), StatusCode::OK);
    let by_pid_json = read_json(by_pid).await;
    assert!(by_pid_json["delivery_instructions"]["[whispering]"].is_string());

    // 4. Create a cloned voice and confirm MCP list_voices & get_voice expose compatible_models.
    let create_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/voices")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "name": "Studio Clone", "language": "en" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::OK);
    let created_json = read_json(create_resp).await;
    assert!(created_json["compatible_models"].is_array());

    let mcp_list = app
        .clone()
        .oneshot(
            Request::post("/mcp")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": { "name": "list_voices", "arguments": {} }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_list.status(), StatusCode::OK);
    let ml_json = read_json(mcp_list).await;
    let ml_text = ml_json["result"]["content"][0]["text"].as_str().unwrap();
    let ml_parsed: Value = serde_json::from_str(ml_text).unwrap();
    let mcp_heart = ml_parsed["preset_voices"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["preset_voice_id"] == "af_heart")
        .unwrap();
    assert_eq!(mcp_heart["gender"], "female");
    assert_eq!(mcp_heart["supported_tags"]["syntax"], "pause_only");
    assert_eq!(
        mcp_heart["expression_support"]["supports_emotion_tone"],
        false
    );
    assert!(ml_parsed["cloned_voices"][0]["compatible_models"].is_array());

    let mcp_get = app
        .oneshot(
            Request::post("/mcp")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": { "name": "get_voice", "arguments": { "voice": "Heart" } }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_get.status(), StatusCode::OK);
    let mg_json = read_json(mcp_get).await;
    let mg_text = mg_json["result"]["content"][0]["text"].as_str().unwrap();
    let mg_parsed: Value = serde_json::from_str(mg_text).unwrap();
    assert_eq!(mg_parsed["voice"]["preset_voice_id"], "af_heart");
    assert!(mg_parsed["usage_hint"].as_str().unwrap().contains("Heart"));

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn voice_preview_route_and_tone_patch_work() {
    let (_dir, state) = make_test_state().await;
    let app = build_router(state.clone());

    // 1. Unknown voice returns JSON 404 detail from handler (not empty Axum route 404).
    let missing_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/voices/nonexistent-id/preview")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "text": "Xin chào" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);
    let missing_json = read_json(missing_resp).await;
    assert_eq!(missing_json["detail"], "Voice profile not found");

    // 2. Create a cloned voice, verify tone defaults, PATCH tone DSP, and preview without sample returns 400.
    let create_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/voices")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "Test Tone Voice", "language": "vi" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::OK);
    let created = read_json(create_resp).await;
    let vid = created["id"].as_str().unwrap().to_string();
    assert_eq!(created["pitch_semitones"], 0.0);
    assert_eq!(created["warmth_db"], 0.0);
    assert_eq!(created["brightness_db"], 0.0);

    let patch_resp = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/voices/{vid}"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "pitch_semitones": -1.5,
                        "warmth_db": 2.5,
                        "brightness_db": 1.0,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(patch_resp.status(), StatusCode::OK);
    let patched = read_json(patch_resp).await;
    assert_eq!(patched["pitch_semitones"], -1.5);
    assert_eq!(patched["warmth_db"], 2.5);
    assert_eq!(patched["brightness_db"], 1.0);

    let empty_preview_resp = app
        .oneshot(
            Request::post(format!("/api/v1/voices/{vid}/preview"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "text": "Xin chào" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(empty_preview_resp.status(), StatusCode::BAD_REQUEST);
    let empty_json = read_json(empty_preview_resp).await;
    assert!(
        empty_json["detail"]
            .as_str()
            .unwrap()
            .contains("reference sample")
    );

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn hf_updates_and_update_model_routes_work() {
    let (_dir, state) = make_test_state().await;
    let app = build_router(state.clone());

    let updates_resp = app
        .clone()
        .oneshot(
            Request::get("/api/v1/hf/updates?force=true")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(updates_resp.status(), StatusCode::OK);
    let updates_json = read_json(updates_resp).await;
    assert_eq!(updates_json["updates_available"], 0);
    assert_eq!(updates_json["items"].as_array().unwrap().len(), 0);

    let missing_resp = app
        .oneshot(
            Request::post("/api/v1/hf/update")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "model_id": "nonexistent-id" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);
    let missing_json = read_json(missing_resp).await;
    assert_eq!(missing_json["detail"], "Model not found");

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn timeline_export_rejects_paths_outside_outputs_root_without_oracle() {
    let (dir, state) = make_test_state().await;
    let app = build_router(state.clone());

    let outputs_dir = state.settings.read().await.outputs_dir();
    std::fs::create_dir_all(&outputs_dir).unwrap();
    let outside_file = dir.path().join("outside_secret.wav");
    let missing_outside = dir.path().join("nonexistent_secret.wav");
    std::fs::write(&outside_file, b"not-for-export").unwrap();

    #[cfg(unix)]
    let escape_link = {
        let link = outputs_dir.join("escape_link.wav");
        std::os::unix::fs::symlink(&outside_file, &link).unwrap();
        link
    };

    let create_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/projects")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "Containment Test" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_resp.status(), StatusCode::OK);
    let project_id = read_json(create_resp).await["id"]
        .as_str()
        .unwrap()
        .to_string();

    let tracks_with = |audio_path: String| {
        json!([
            {
                "name": "Voice 1",
                "track_type": "voice",
                "clips": [
                    {
                        "label": "Clip",
                        "audio_path": audio_path,
                        "start_sec": 0.0,
                        "offset_sec": 0.0,
                        "duration_sec": 0.2
                    }
                ]
            }
        ])
    };

    // 1. Absolute existing outside path
    let r_existing = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/projects/{project_id}/export"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "output_format": "wav",
                        "tracks": tracks_with(outside_file.to_string_lossy().into_owned())
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_existing.status(), StatusCode::BAD_REQUEST);
    let existing_bytes = r_existing.into_body().collect().await.unwrap().to_bytes();
    let existing_json: Value = serde_json::from_slice(&existing_bytes).unwrap();
    assert_eq!(existing_json["detail"], "Invalid clip audio path");

    // 2. Absolute non-existent outside path -> identical response bytes (no existence oracle)
    let r_missing = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/projects/{project_id}/export"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "output_format": "wav",
                        "tracks": tracks_with(missing_outside.to_string_lossy().into_owned())
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_missing.status(), StatusCode::BAD_REQUEST);
    let missing_bytes = r_missing.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(missing_bytes, existing_bytes);

    // 3. Relative traversal
    let r_trav = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/projects/{project_id}/export"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "output_format": "wav",
                        "tracks": tracks_with("../outside_secret.wav".to_string())
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_trav.status(), StatusCode::BAD_REQUEST);
    let trav_bytes = r_trav.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(trav_bytes, existing_bytes);

    // 4. Symlink inside outputs_dir pointing outside
    #[cfg(unix)]
    {
        for link_ref in [
            "escape_link.wav".to_string(),
            escape_link.to_string_lossy().into_owned(),
        ] {
            let r_link = app
                .clone()
                .oneshot(
                    Request::post(format!("/api/v1/projects/{project_id}/export"))
                        .header(header::HOST, "127.0.0.1:6868")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            json!({
                                "output_format": "wav",
                                "tracks": tracks_with(link_ref)
                            })
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(r_link.status(), StatusCode::BAD_REQUEST);
            let link_bytes = r_link.into_body().collect().await.unwrap().to_bytes();
            assert_eq!(link_bytes, existing_bytes);
        }
    }

    // 5. DB-stored outside path exported with tracks omitted (null)
    let save_resp = app
        .clone()
        .oneshot(
            Request::put(format!("/api/v1/projects/{project_id}"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "name": "Containment Test",
                        "tracks": tracks_with(outside_file.to_string_lossy().into_owned())
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(save_resp.status(), StatusCode::OK);

    let r_db = app
        .oneshot(
            Request::post(format!("/api/v1/projects/{project_id}/export"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "output_format": "wav" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_db.status(), StatusCode::BAD_REQUEST);
    let db_bytes = r_db.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(db_bytes, existing_bytes);

    state.queue.stop().await;
    state.db.close().await;
}
