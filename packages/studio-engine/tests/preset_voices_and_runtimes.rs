// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Integration tests for preset voice routes and on-demand runtime downloader.

use std::collections::HashSet;
use std::fs;
use std::io::{Cursor, Write};
use std::sync::Arc;
use std::sync::atomic::AtomicU16;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use axum::routing::get;
use axum::Router;
use flate2::Compression;
use flate2::write::GzEncoder;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use studio_engine::build_router;
use studio_engine::config::Settings;
use studio_engine::db::Database;
use studio_engine::events::EventBus;
use studio_engine::hardware::detect_hardware;
use studio_engine::hf::catalog::find_catalog_entry;
use studio_engine::hf::downloader::DownloadRegistry;
use studio_engine::hf::inspector::{classify_task, select_driver};
use studio_engine::model_voices::{
    discover_model_voices, voice_preview_cache_dir, voice_preview_cache_key,
};
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::SecurityState;
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tar::{Builder, Header};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, RwLock, watch};
use tower::ServiceExt;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

static ENV_LOCK: Mutex<()> = Mutex::const_new(());

fn minimal_wav_bytes(sr: u32, frames: u32) -> Vec<u8> {
    let data_len = frames * 2;
    let mut buf = Vec::with_capacity(44 + data_len as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_len).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16_u32.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&1_u16.to_le_bytes());
    buf.extend_from_slice(&sr.to_le_bytes());
    buf.extend_from_slice(&(sr * 2).to_le_bytes());
    buf.extend_from_slice(&2_u16.to_le_bytes());
    buf.extend_from_slice(&16_u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());
    buf.resize(44 + data_len as usize, 1);
    buf
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    hex
}

fn build_ort_tgz(lib_entry_path: &str, payload: &[u8]) -> Vec<u8> {
    let enc = GzEncoder::new(Vec::new(), Compression::default());
    let mut tar = Builder::new(enc);
    let mut header = Header::new_gnu();
    header.set_size(payload.len() as u64);
    header.set_mode(0o755);
    header.set_cksum();
    tar.append_data(&mut header, lib_entry_path, payload).unwrap();
    let enc = tar.into_inner().unwrap();
    enc.finish().unwrap()
}

fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let cursor = Cursor::new(Vec::new());
    let mut zip = ZipWriter::new(cursor);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    for (name, data) in entries {
        zip.start_file(*name, opts).unwrap();
        zip.write_all(data).unwrap();
    }
    zip.finish().unwrap().into_inner()
}

async fn make_test_state() -> (tempfile::TempDir, Arc<AppState>) {
    let tmp = tempfile::tempdir().unwrap();
    let cfg = Settings::for_dirs(tmp.path().join("data"), tmp.path().join("hf"));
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
        http_client: reqwest::Client::builder().no_proxy().build().unwrap(),
        shutdown: watch::Sender::new(false),
    });
    (tmp, state)
}

async fn read_json(resp: axum::response::Response) -> Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn preset_voice_routes_sync_meta_bundled_and_preview_cache() {
    let (tmp, state) = make_test_state().await;
    let app = build_router(state.clone());

    // 1. Seed a Kokoro model and a viXTTS model with bundled WAV samples.
    let kokoro_dir = tmp.path().join("models/kokoro");
    fs::create_dir_all(&kokoro_dir).unwrap();
    let kokoro = state
        .db
        .insert_model(
            "hexgrad/Kokoro-82M",
            "main",
            "tts",
            "kokoro-onnx",
            &kokoro_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();

    let vixtts_dir = tmp.path().join("models/vixtts");
    fs::create_dir_all(vixtts_dir.join("samples")).unwrap();
    let wav = minimal_wav_bytes(24000, 2400);
    fs::write(vixtts_dir.join("vi_sample.wav"), &wav).unwrap();
    fs::write(vixtts_dir.join("samples/nam-truyen-cam.wav"), &wav).unwrap();
    let vixtts = state
        .db
        .insert_model(
            "capleaf/viXTTS",
            "main",
            "tts",
            "coqui-tts",
            &vixtts_dir.to_string_lossy(),
            2048,
            "ready",
        )
        .await
        .unwrap();

    // GET /api/v1/models/{id}/voices syncs Kokoro presets into voice_profiles.
    let kv_resp = app
        .clone()
        .oneshot(
            Request::get(format!("/api/v1/models/{}/voices", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(kv_resp.status(), StatusCode::OK);
    let kv_json = read_json(kv_resp).await;
    assert_eq!(kv_json["model_id"], kokoro.id);
    assert_eq!(kv_json["source"], "builtin");
    let k_voices = kv_json["voices"].as_array().unwrap();
    assert!(!k_voices.is_empty());
    assert_eq!(k_voices[0]["id"], "af_heart");
    assert_eq!(k_voices[0]["gender"], "female");
    assert_eq!(k_voices[0]["accent"], "us");
    assert_eq!(k_voices[0]["preview_cached"], false);

    // PATCH invalid gender -> 400.
    let bad_meta = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/models/{}/voices/meta", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice_id": "af_heart", "gender": "robot" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_meta.status(), StatusCode::BAD_REQUEST);

    // PATCH favorite only must NOT flip is_customized to true.
    let fav_resp = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/models/{}/voices/meta", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice_id": "af_heart", "favorite": true }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(fav_resp.status(), StatusCode::OK);
    let fav_json = read_json(fav_resp).await;
    assert_eq!(fav_json["voice"]["favorite"], true);
    assert_eq!(fav_json["voice"]["is_customized"], false);

    // PATCH metadata edit sets is_customized = true.
    let edit_resp = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/models/{}/voices/meta", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice_id": "af_heart", "name": "My Heart", "style": "warm" })
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(edit_resp.status(), StatusCode::BAD_REQUEST);

    let edit_ok = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/models/{}/voices/meta", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice_id": "af_heart", "name": "My Heart", "style": "calm" })
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(edit_ok.status(), StatusCode::OK);
    let edit_json = read_json(edit_ok).await;
    assert_eq!(edit_json["voice"]["name"], "My Heart");
    assert_eq!(edit_json["voice"]["style"], "calm");
    assert_eq!(edit_json["voice"]["favorite"], true);
    assert_eq!(edit_json["voice"]["is_customized"], true);

    // PATCH reset_meta restores default name and clears is_customized.
    let reset_resp = app
        .clone()
        .oneshot(
            Request::patch(format!("/api/v1/models/{}/voices/meta", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "voice_id": "af_heart", "reset_meta": true }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(reset_resp.status(), StatusCode::OK);
    let reset_json = read_json(reset_resp).await;
    assert_eq!(reset_json["voice"]["name"], "Heart");
    assert_eq!(reset_json["voice"]["is_customized"], false);

    // Bundled WAV route + traversal rejection.
    let bundled_ok = app
        .clone()
        .oneshot(
            Request::get(format!(
                "/api/v1/models/{}/voices/bundled?voice_id=nam-truyen-cam",
                vixtts.id
            ))
            .header(header::HOST, "127.0.0.1:6868")
            .body(Body::empty())
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bundled_ok.status(), StatusCode::OK);
    assert_eq!(
        bundled_ok.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );

    let bundled_bad = app
        .clone()
        .oneshot(
            Request::get(format!(
                "/api/v1/models/{}/voices/bundled?voice_id=..%2Fsecret",
                vixtts.id
            ))
            .header(header::HOST, "127.0.0.1:6868")
            .body(Body::empty())
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bundled_bad.status(), StatusCode::NOT_FOUND);

    // POST /preview for bundled voice returns cached bundled URL.
    let prev_bundled = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/models/{}/voices/preview", vixtts.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "voice_id": "nam-truyen-cam" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(prev_bundled.status(), StatusCode::OK);
    let pb_json = read_json(prev_bundled).await;
    assert_eq!(pb_json["cached"], true);
    assert_eq!(
        pb_json["audio_url"],
        format!("/api/v1/models/{}/voices/bundled?voice_id=nam-truyen-cam", vixtts.id)
    );

    // Preview cache key validation + serving pre-populated WAV.
    let bad_key = app
        .clone()
        .oneshot(
            Request::get("/api/v1/models/voice-previews/not-hex-key")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_key.status(), StatusCode::BAD_REQUEST);

    let key = voice_preview_cache_key(&kokoro.hf_repo_id, Some("af_heart"));
    let missing_resp = app
        .clone()
        .oneshot(
            Request::get(format!("/api/v1/models/voice-previews/{key}"))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::NOT_FOUND);

    let cache_dir = voice_preview_cache_dir(&state.settings.read().await.clone());
    fs::create_dir_all(&cache_dir).unwrap();
    fs::write(cache_dir.join(format!("{key}.wav")), &wav).unwrap();

    let prev_cached = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/models/{}/voices/preview", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "voice_id": "af_heart" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(prev_cached.status(), StatusCode::OK);
    let pc_json = read_json(prev_cached).await;
    assert_eq!(pc_json["cached"], true);
    assert_eq!(
        pc_json["audio_url"],
        format!("/api/v1/models/voice-previews/{key}")
    );

    let serve_cached = app
        .oneshot(
            Request::get(format!("/api/v1/models/voice-previews/{key}"))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(serve_cached.status(), StatusCode::OK);
    assert_eq!(
        serve_cached.headers().get(header::CONTENT_TYPE).unwrap(),
        "audio/wav"
    );

    // Deleting the model cleans up cached preview WAVs.
    let del_app = build_router(state.clone());
    let del_resp = del_app
        .oneshot(
            Request::delete(format!("/api/v1/models/{}", kokoro.id))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_resp.status(), StatusCode::OK);
    assert!(!cache_dir.join(format!("{key}.wav")).exists());

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn runtime_provisioner_downloads_and_verifies_ort_and_espeak() {
    let _guard = ENV_LOCK.lock().await;
    let tmp = tempfile::tempdir().unwrap();
    let cfg = Settings::for_dirs(tmp.path().join("data"), tmp.path().join("hf"));
    cfg.ensure_dirs().unwrap();

    let ort_tgz = build_ort_tgz("onnxruntime-osx-arm64-1.22.0/lib/libonnxruntime.1.22.0.dylib", b"ort-dylib");
    let ort_tgz_sha = sha256_hex(&ort_tgz);
    let ort_zip = build_zip(&[("onnxruntime-win-x64-1.22.0/lib/onnxruntime.dll", b"ort-dll")]);
    let ort_zip_sha = sha256_hex(&ort_zip);
    let espeak_whl = build_zip(&[
        ("espeakng_loader/libespeak-ng.dylib", b"espeak-lib"),
        ("espeakng_loader/espeak-ng-data/phontab", b"phontab-data"),
    ]);
    let espeak_sha = sha256_hex(&espeak_whl);
    let bad_whl = build_zip(&[
        ("espeakng_loader/libespeak-ng.dylib", b"espeak-lib"),
        ("espeakng_loader/espeak-ng-data/../../escape.txt", b"boom"),
    ]);

    let tgz_bytes = Arc::new(ort_tgz);
    let zip_bytes = Arc::new(ort_zip);
    let whl_bytes = Arc::new(espeak_whl);
    let bad_bytes = Arc::new(bad_whl);

    let mock_app = Router::new()
        .route(
            "/ort.tgz",
            get({
                let b = tgz_bytes.clone();
                move || {
                    let b = b.clone();
                    async move { b.as_ref().clone() }
                }
            }),
        )
        .route(
            "/ort.zip",
            get({
                let b = zip_bytes.clone();
                move || {
                    let b = b.clone();
                    async move { b.as_ref().clone() }
                }
            }),
        )
        .route(
            "/espeak.whl",
            get({
                let b = whl_bytes.clone();
                move || {
                    let b = b.clone();
                    async move { b.as_ref().clone() }
                }
            }),
        )
        .route(
            "/bad.whl",
            get({
                let b = bad_bytes.clone();
                move || {
                    let b = b.clone();
                    async move { b.as_ref().clone() }
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, mock_app).await.unwrap();
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let prov = RuntimeProvisioner::new();
    let bus = EventBus::default();
    let mut rx = bus.subscribe();

    // 1. Download & verify ORT .tgz.
    unsafe {
        std::env::set_var("VOICE_STUDIO_ORT_ARCHIVE_URL", format!("http://{addr}/ort.tgz"));
        std::env::set_var("VOICE_STUDIO_ORT_ARCHIVE_SHA256", &ort_tgz_sha);
    }
    let ort_path = prov.ensure_ort_dylib(&client, &cfg, Some(&bus)).await.unwrap();
    assert!(ort_path.is_file());
    assert_eq!(fs::read(&ort_path).unwrap(), b"ort-dylib");

    let mut statuses = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        if ev.event_type == "runtime.progress"
            && let Some(s) = ev.data.get("status").and_then(Value::as_str)
        {
            statuses.push(s.to_string());
        }
    }
    assert!(statuses.iter().any(|s| s == "downloading"));
    assert!(statuses.iter().any(|s| s == "extracting"));
    assert!(statuses.iter().any(|s| s == "completed"));

    // 2. Download & verify ORT .zip into a separate temp data dir.
    let cfg_zip = Settings::for_dirs(tmp.path().join("data_zip"), tmp.path().join("hf"));
    cfg_zip.ensure_dirs().unwrap();
    unsafe {
        std::env::set_var("VOICE_STUDIO_ORT_ARCHIVE_URL", format!("http://{addr}/ort.zip"));
        std::env::set_var("VOICE_STUDIO_ORT_ARCHIVE_SHA256", &ort_zip_sha);
    }
    let ort_zip_path = prov.ensure_ort_dylib(&client, &cfg_zip, None).await.unwrap();
    assert!(ort_zip_path.is_file());
    assert_eq!(fs::read(&ort_zip_path).unwrap(), b"ort-dll");

    // 3. Reject SHA-256 mismatch for espeak wheel.
    let cfg_bad_sha = Settings::for_dirs(tmp.path().join("data_bad_sha"), tmp.path().join("hf"));
    cfg_bad_sha.ensure_dirs().unwrap();
    unsafe {
        std::env::set_var("VOICE_STUDIO_ESPEAK_WHEEL_URL", format!("http://{addr}/espeak.whl"));
        std::env::set_var("VOICE_STUDIO_ESPEAK_WHEEL_SHA256", "0".repeat(64));
    }
    let err_sha = prov.ensure_espeak_ng_runtime(&client, &cfg_bad_sha, None).await;
    if cfg_bad_sha.runtimes_dir().join("espeak-ng/libespeak-ng.dylib").exists()
        || std::path::Path::new("/opt/homebrew/lib/libespeak-ng.dylib").is_file()
        || std::path::Path::new("/usr/local/lib/libespeak-ng.dylib").is_file()
    {
        // System espeak-ng short-circuits before download; skip download assertion on such hosts.
    } else {
        assert!(err_sha.is_err());
    }

    // 4. Reject Zip Slip path traversal in espeak wheel.
    let cfg_slip = Settings::for_dirs(tmp.path().join("data_slip"), tmp.path().join("hf"));
    cfg_slip.ensure_dirs().unwrap();
    unsafe {
        std::env::set_var("VOICE_STUDIO_ESPEAK_WHEEL_URL", format!("http://{addr}/bad.whl"));
        std::env::remove_var("VOICE_STUDIO_ESPEAK_WHEEL_SHA256");
    }
    let err_slip = prov.ensure_espeak_ng_runtime(&client, &cfg_slip, None).await;
    if std::path::Path::new("/opt/homebrew/lib/libespeak-ng.dylib").is_file()
        || std::path::Path::new("/usr/local/lib/libespeak-ng.dylib").is_file()
    {
        // System espeak-ng already satisfies resolve_espeak_ng_dylib.
    } else {
        assert!(err_slip.is_err());
    }

    // 5. Download valid espeak wheel (using clean dir & checking only when system espeak absent).
    let cfg_espeak = Settings::for_dirs(tmp.path().join("data_espeak"), tmp.path().join("hf"));
    cfg_espeak.ensure_dirs().unwrap();
    unsafe {
        std::env::set_var("VOICE_STUDIO_ESPEAK_WHEEL_URL", format!("http://{addr}/espeak.whl"));
        std::env::set_var("VOICE_STUDIO_ESPEAK_WHEEL_SHA256", &espeak_sha);
    }
    let (lib_path, _data_dir) = prov.ensure_espeak_ng_runtime(&client, &cfg_espeak, None).await.unwrap();
    assert!(lib_path.is_file());

    unsafe {
        std::env::remove_var("VOICE_STUDIO_ORT_ARCHIVE_URL");
        std::env::remove_var("VOICE_STUDIO_ORT_ARCHIVE_SHA256");
        std::env::remove_var("VOICE_STUDIO_ESPEAK_WHEEL_URL");
        std::env::remove_var("VOICE_STUDIO_ESPEAK_WHEEL_SHA256");
    }
    server.abort();
}

#[tokio::test]
async fn qwen3_custom_voices_and_new_catalog_entries() {
    let (tmp, state) = make_test_state().await;
    let cfg = state.settings.read().await.clone();

    let custom_dir = tmp.path().join("models/qwen3-custom");
    let base_dir = tmp.path().join("models/qwen3-base");
    let design_dir = tmp.path().join("models/qwen3-design");
    fs::create_dir_all(&custom_dir).unwrap();
    fs::create_dir_all(&base_dir).unwrap();
    fs::create_dir_all(&design_dir).unwrap();

    let qwen_custom = state
        .db
        .insert_model(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            "main",
            "tts",
            "qwen3-tts",
            &custom_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();
    let qwen_base = state
        .db
        .insert_model(
            "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
            "main",
            "tts",
            "qwen3-tts",
            &base_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();
    let qwen_design = state
        .db
        .insert_model(
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
            "main",
            "tts",
            "qwen3-tts",
            &design_dir.to_string_lossy(),
            1024,
            "ready",
        )
        .await
        .unwrap();

    let (src_custom, voices_custom) = discover_model_voices(&qwen_custom, &cfg, None).await;
    assert_eq!(src_custom, "builtin");
    assert_eq!(voices_custom.len(), 9);
    assert!(voices_custom.iter().any(|v| v.id == "Vivian" && v.is_default));
    assert!(voices_custom.iter().any(|v| v.id == "Ryan"));
    assert!(voices_custom.iter().any(|v| v.id == "Sohee"));

    let (_src_base, voices_base) = discover_model_voices(&qwen_base, &cfg, None).await;
    assert!(voices_base.is_empty());

    let (_src_design, voices_design) = discover_model_voices(&qwen_design, &cfg, None).await;
    assert!(voices_design.is_empty());

    for (repo, driver) in [
        ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "qwen3-tts"),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "qwen3-tts"),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", "qwen3-tts"),
        ("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice", "qwen3-tts"),
        ("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", "qwen3-tts"),
        ("ResembleAI/chatterbox", "chatterbox"),
        ("ResembleAI/chatterbox-turbo", "chatterbox"),
        ("YatharthS/LuxTTS", "luxtts"),
    ] {
        let entry = find_catalog_entry(repo).unwrap_or_else(|| panic!("missing catalog: {repo}"));
        assert_eq!(entry.recommended_driver, driver);
        assert_eq!(classify_task(repo, None, &[], &json!({})), "tts");
        let (rec, _) = select_driver(repo, &[], &[], &json!({}), &state.hardware);
        assert_eq!(rec, driver);
    }
}
