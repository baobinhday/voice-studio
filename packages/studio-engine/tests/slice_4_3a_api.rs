// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Integration tests for Phase 4 Slice 4.3A (Timeline, Production, Music, and Streamable HTTP `/mcp`).

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use studio_engine::build_router;
use studio_engine::config::Settings;
use studio_engine::db::{Database, NewMusicTrack};
use studio_engine::events::EventBus;
use studio_engine::hardware::detect_hardware;
use studio_engine::hf::downloader::DownloadRegistry;
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::SecurityState;
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tokio::sync::{RwLock, watch};
use tower::ServiceExt;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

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
    buf.resize(44 + data_len as usize, 0);
    buf
}

fn multipart_body(boundary: &str, filename: &str, content_type: &str, bytes: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn build_minimal_epub() -> Vec<u8> {
    let cursor = std::io::Cursor::new(Vec::new());
    let mut writer = ZipWriter::new(cursor);
    let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
    writer
        .start_file("META-INF/container.xml", opts)
        .expect("container");
    writer
        .write_all(
            br#"<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"#,
        )
        .expect("write container");
    writer.start_file("OEBPS/content.opf", opts).expect("opf");
    writer
        .write_all(
            br#"<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>Test EPUB Book</dc:title>
    <dc:creator>Rust Author</dc:creator>
  </metadata>
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="ch1"/></spine>
</package>"#,
        )
        .expect("write opf");
    writer.start_file("OEBPS/ch1.xhtml", opts).expect("ch1");
    writer
        .write_all(
            br#"<html><body><h1>Chapter One</h1><p>This is a sample chapter inside a minimal EPUB archive for testing.</p></body></html>"#,
        )
        .expect("write ch1");
    writer.finish().expect("finish epub").into_inner()
}

async fn make_state() -> (tempfile::TempDir, Arc<AppState>) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let data_dir = tmp.path().join("data");
    let hf_home = tmp.path().join("hf");
    let mut cfg = Settings::for_dirs(data_dir, hf_home);
    cfg.drivers_dir = tmp.path().join("drivers");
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
        http_client: reqwest::Client::new(),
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
async fn timeline_project_crud_and_audio_upload() {
    let (_tmp, state) = make_state().await;
    let app = build_router(state);

    let (st, created) = send_json(
        &app,
        "POST",
        "/api/v1/projects",
        Some(json!({ "name": "Podcast Ep 1", "project_type": "timeline" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let pid = created["id"].as_str().expect("id").to_string();
    assert_eq!(created["tracks"].as_array().expect("tracks").len(), 2);

    let (st, list) = send_json(&app, "GET", "/api/v1/projects", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list["projects"].as_array().expect("list").len(), 1);

    let boundary = "----vs-timeline-boundary";
    let wav = minimal_wav_bytes(24_000, 12_000);
    let upload_req = Request::builder()
        .method("POST")
        .uri(format!("/api/v1/projects/{pid}/upload-audio"))
        .header(header::HOST, "127.0.0.1:6868")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(multipart_body(boundary, "bgm.wav", "audio/wav", &wav)))
        .expect("upload req");
    let resp = app.clone().oneshot(upload_req).await.expect("upload resp");
    assert_eq!(resp.status(), StatusCode::OK);
    let upload_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert!((upload_json["duration_sec"].as_f64().unwrap() - 0.5).abs() < 0.05);
    let audio_path = upload_json["audio_path"].as_str().expect("path").to_string();

    let (st, updated) = send_json(
        &app,
        "PUT",
        &format!("/api/v1/projects/{pid}"),
        Some(json!({
            "name": "Podcast Ep 1 Final",
            "tracks": [{
                "name": "Voice",
                "track_type": "voice",
                "gain_db": 0.0,
                "pan": 0.0,
                "muted": false,
                "solo": false,
                "clips": [{
                    "label": "Intro",
                    "audio_path": audio_path,
                    "start_sec": 0.0,
                    "duration_sec": 0.5
                }]
            }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(updated["name"], "Podcast Ep 1 Final");
    assert_eq!(updated["tracks"].as_array().expect("tracks").len(), 1);
    assert_eq!(updated["tracks"][0]["clips"].as_array().expect("clips").len(), 1);

    let (st, fetched) = send_json(&app, "GET", &format!("/api/v1/projects/{pid}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched["id"], pid);

    let (st, del) = send_json(&app, "DELETE", &format!("/api/v1/projects/{pid}"), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(del["deleted"], true);

    let (st, _) = send_json(&app, "GET", &format!("/api/v1/projects/{pid}"), None).await;
    assert_eq!(st, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn production_srt_parse_bundle_zip_and_ebook_import() {
    let (_tmp, state) = make_state().await;
    let outputs_dir = state.settings.read().await.outputs_dir();
    fs::write(outputs_dir.join("out1.wav"), minimal_wav_bytes(24_000, 2400)).expect("out1");
    let app = build_router(state);

    // SRT parse
    let srt = "\u{feff}1\r\n00:00:00,200 --> 00:00:02,500\r\nXin chào thế giới\r\n\r\n2\r\n00:00:03.000 --> 00:00:05.100\r\nDòng hai\r\n";
    let (st, parsed) = send_json(
        &app,
        "POST",
        "/api/v1/dubbing/srt/parse",
        Some(json!({ "srt_text": srt })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(parsed["count"], 2);
    assert_eq!(parsed["entries"][0]["text"], "Xin chào thế giới");

    // Bundle ZIP valid
    let (st, bundled) = send_json(
        &app,
        "POST",
        "/api/v1/dubbing/bundle-zip",
        Some(json!({
            "files": [{ "output_filename": "out1.wav", "archive_name": "tap1.wav" }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bundled["count"], 1);
    let zip_name = bundled["filename"].as_str().expect("zip name");
    assert!(outputs_dir.join(zip_name).is_file());

    // Bundle ZIP rejects traversal
    let (st, _) = send_json(
        &app,
        "POST",
        "/api/v1/dubbing/bundle-zip",
        Some(json!({
            "files": [{ "output_filename": "../secret.txt", "archive_name": "x.txt" }]
        })),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // Audiobook import (.md)
    let md_bytes = b"# Chapter 1: Start\nHello world paragraph one.\n\n# Chapter 2: Next\nSecond chapter body.";
    let boundary = "----vs-book-md";
    let req = Request::builder()
        .method("POST")
        .uri("/api/v1/audiobook/import")
        .header(header::HOST, "127.0.0.1:6868")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(multipart_body(
            boundary,
            "novel.md",
            "text/markdown",
            md_bytes,
        )))
        .expect("md req");
    let resp = app.clone().oneshot(req).await.expect("md resp");
    assert_eq!(resp.status(), StatusCode::OK);
    let md_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(md_json["chapters_count"], 2);

    // Audiobook import (.epub)
    let epub_bytes = build_minimal_epub();
    let boundary2 = "----vs-book-epub";
    let req2 = Request::builder()
        .method("POST")
        .uri("/api/v1/audiobook/import")
        .header(header::HOST, "127.0.0.1:6868")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary2}"),
        )
        .body(Body::from(multipart_body(
            boundary2,
            "book.epub",
            "application/epub+zip",
            &epub_bytes,
        )))
        .expect("epub req");
    let resp2 = app.clone().oneshot(req2).await.expect("epub resp");
    assert_eq!(resp2.status(), StatusCode::OK);
    let epub_json: Value =
        serde_json::from_slice(&resp2.into_body().collect().await.expect("b").to_bytes())
            .expect("json");
    assert_eq!(epub_json["title"], "Test EPUB Book");
    assert_eq!(epub_json["author"], "Rust Author");
    assert_eq!(epub_json["chapters_count"], 1);
    assert_eq!(epub_json["chapters"][0]["title"], "Chapter One");
}

#[tokio::test]
async fn music_tracks_crud_stems_zip_and_missing_model_424() {
    let (_tmp, state) = make_state().await;
    let outputs_dir = state.settings.read().await.outputs_dir();
    let audio_path = outputs_dir.join("music_test123.wav");
    fs::write(&audio_path, minimal_wav_bytes(44_100, 4410)).expect("music wav");
    let stems_dir = outputs_dir.join("stems_track-0001-a");
    fs::create_dir_all(&stems_dir).expect("stems dir");
    let vocals_path = stems_dir.join("vocals.wav");
    fs::write(&vocals_path, minimal_wav_bytes(44_100, 4410)).expect("vocals wav");

    let stems_json = json!({ "vocals": vocals_path.to_string_lossy() }).to_string();
    let row = state
        .db
        .insert_music_track(NewMusicTrack {
            id: Some("track-0001-abc"),
            title: "Test Song",
            mode: "create",
            parent_track_id: None,
            model_id: None,
            voice_id: None,
            prompt: "lofi beat",
            lyrics: "",
            style_tags: "lofi",
            instrumental: true,
            language: Some("en"),
            bpm: Some(90),
            musical_key: Some("C"),
            duration_sec: 12.0,
            sample_rate: 44_100,
            seed: Some(42),
            audio_path: &audio_path.to_string_lossy(),
            stems_json: &stems_json,
            params_json: "{}",
        })
        .await
        .expect("insert music track");

    let app = build_router(state);

    let (st, list) = send_json(&app, "GET", "/api/v1/music/tracks", None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(list["tracks"].as_array().expect("tracks").len(), 1);

    let (st, fetched) = send_json(&app, "GET", &format!("/api/v1/music/tracks/{}", row.id), None).await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(fetched["track"]["title"], "Test Song");
    assert_eq!(fetched["track"]["stems"]["vocals"]["available"], true);

    let stem_req = Request::builder()
        .method("GET")
        .uri(format!("/api/v1/music/tracks/{}/stems/vocals", row.id))
        .header(header::HOST, "127.0.0.1:6868")
        .body(Body::empty())
        .expect("stem req");
    let stem_resp = app.clone().oneshot(stem_req).await.expect("stem resp");
    assert_eq!(stem_resp.status(), StatusCode::OK);

    let (st, zip_res) = send_json(
        &app,
        "POST",
        &format!("/api/v1/music/tracks/{}/stems-zip", row.id),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(zip_res["count"], 1);

    // No music model installed -> HTTP 424 missing_models
    let (st, err_424) = send_json(
        &app,
        "POST",
        "/api/v1/music/generate",
        Some(json!({ "prompt": "upbeat pop song" })),
    )
    .await;
    assert_eq!(st, StatusCode::FAILED_DEPENDENCY);
    assert_eq!(err_424["detail"]["code"], "missing_models");

    let (st, del) = send_json(
        &app,
        "DELETE",
        &format!("/api/v1/music/tracks/{}", row.id),
        None,
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(del["deleted"], true);
    assert!(!audio_path.exists());
}

#[tokio::test]
async fn mcp_streamable_http_protocol_and_tools() {
    let (_tmp, state) = make_state().await;
    let app = build_router(state);

    // initialize
    let (st, init) = send_json(
        &app,
        "POST",
        "/mcp",
        Some(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(init["result"]["serverInfo"]["name"], "Voice Studio");

    // notification -> 202
    let (st, _) = send_json(
        &app,
        "POST",
        "/mcp",
        Some(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);

    // tools/list -> all 12 tools
    let (st, listed) = send_json(
        &app,
        "POST",
        "/mcp",
        Some(json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let names: HashSet<&str> = listed["result"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for expected in [
        "list_models",
        "inspect_hf_model",
        "install_hf_model",
        "list_voices",
        "clone_voice",
        "speak_text",
        "transcribe_audio",
        "render_dialogue",
        "dub_srt",
        "export_audiobook",
        "get_job_status",
        "get_system_status",
    ] {
        assert!(names.contains(expected), "missing MCP tool {expected}");
    }

    // tools/call get_system_status / list_models / list_voices / get_job_status
    for (idx, tool, args) in [
        (3, "get_system_status", json!({})),
        (4, "list_models", json!({})),
        (5, "list_voices", json!({})),
        (6, "get_job_status", json!({ "job_id": "nonexistent" })),
    ] {
        let (st, res) = send_json(
            &app,
            "POST",
            "/mcp",
            Some(json!({
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": { "name": tool, "arguments": args }
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(res["result"]["isError"], false, "tool {tool} errored: {res}");
    }

    // unknown tool -> isError: true
    let (st, bad) = send_json(
        &app,
        "POST",
        "/mcp",
        Some(json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "does_not_exist", "arguments": {} }
        })),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(bad["result"]["isError"], true);
}
