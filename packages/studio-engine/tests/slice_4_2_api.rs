// Modified in 2026 by the baobinhday/voice-studio fork. See NOTICE.
//! Integration tests for Phase 4 Slice 4.2 (adapters, models, voices, TTS/STT, OpenAI `/v1/*`).

use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU16;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use studio_engine::build_router;
use studio_engine::config::Settings;
use studio_engine::db::{Database, NewModel};
use studio_engine::events::EventBus;
use studio_engine::hardware::detect_hardware;
use studio_engine::hf::downloader::DownloadRegistry;
use studio_engine::queue::PriorityJobQueue;
use studio_engine::security::SecurityState;
use studio_engine::state::AppState;
use studio_engine::workers::{EnvProvisioner, ModelPool, RuntimeProvisioner, SlotMode};
use tokio::sync::{RwLock, watch};
use tower::ServiceExt;

const FAKE_NATIVE_WORKER: &str = r#"#!/usr/bin/env python3
import base64, json, os, struct, sys, time, wave

def write_tone_wav(path, sr=16000, frames=1600):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * frames, *([1000] * frames)))

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}
    if method == "ping":
        res = {"status": "ok"}
    elif method == "load":
        res = {"loaded": True}
    elif method == "list_voices":
        res = {"voices": [{"id": "maichi", "name": "Mai Chi", "language": "vi", "is_default": True}]}
    elif method == "synthesize":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"stage": "generating", "progress": 0.5, "message": "half"},
        }) + "\n")
        sys.stdout.flush()
        out_path = params["output_path"]
        with open(os.path.join(os.path.dirname(out_path), "last_synthesize.json"), "w") as f:
            json.dump(params, f)
        if "boom" in params["text"]:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "boom"}}) + "\n")
            sys.stdout.flush()
            continue
        write_tone_wav(out_path, sr=24000, frames=2400)
        if params.get("stream") and "live" in params["text"]:
            for seq in range(2):
                pcm = struct.pack("<1200h", *([1000] * 1200))
                sys.stdout.write(json.dumps({
                    "jsonrpc": "2.0",
                    "method": "notifications/audio_chunk",
                    "params": {"seq": seq, "pcm_b64": base64.b64encode(pcm).decode(), "sample_rate": 24000, "is_final": False},
                }) + "\n")
                sys.stdout.flush()
                # Hold the second half until the test has received the first one.
                release = os.path.join(os.path.dirname(out_path), "release")
                deadline = time.time() + 10
                while seq == 0 and not os.path.exists(release) and time.time() < deadline:
                    time.sleep(0.01)
        res = {"audio_path": out_path, "sample_rate": 24000, "duration_sec": 0.1}
    elif method == "transcribe":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {"stage": "transcribing", "progress": 0.8},
        }) + "\n")
        sys.stdout.flush()
        res = {
            "text": "xin chao viet nam",
            "language": "vi",
            "segments": [{"start": 0.0, "end": 1.25, "text": "xin chao viet nam"}],
        }
    elif method == "unload":
        res = {"unloaded": True}
    elif method == "shutdown":
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"shutdown": True}}) + "\n")
        sys.stdout.flush()
        break
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "unknown"}}) + "\n")
        sys.stdout.flush()
        continue
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\n")
    sys.stdout.flush()
"#;

fn write_exec(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, body).unwrap();
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

fn build_wav_bytes(sr: u32, frames: usize) -> Vec<u8> {
    let data_len = (frames * 2) as u32;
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

fn multipart_file_body(boundary: &str, filename: &str, bytes: &[u8], fields: &[(&str, &str)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (k, v) in fields {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n").as_bytes());
    }
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

async fn make_state_with_native_drivers() -> (tempfile::TempDir, Arc<AppState>) {
    let tmp = tempfile::tempdir().unwrap();
    let data_dir = tmp.path().join("data");
    let hf_home = tmp.path().join("hf");
    let drivers_dir = tmp.path().join("drivers");
    let native_dir = tmp.path().join("native-bin");

    // Two pure-native test drivers pointing at fake JSON-RPC python executables.
    let tts_drv = drivers_dir.join("fake_tts");
    fs::create_dir_all(&tts_drv).unwrap();
    fs::write(
        tts_drv.join("manifest.yaml"),
        "id: fake-tts\nname: Fake TTS\nversion: \"1.0.0\"\ntask: tts\nruntime: native\nnative_binary: vs-worker-onnx\n",
    )
    .unwrap();
    let stt_drv = drivers_dir.join("fake_stt");
    fs::create_dir_all(&stt_drv).unwrap();
    fs::write(
        stt_drv.join("manifest.yaml"),
        "id: fake-stt\nname: Fake STT\nversion: \"1.0.0\"\ntask: stt\nruntime: native\nnative_binary: vs-worker-whisper\n",
    )
    .unwrap();

    write_exec(&native_dir.join("vs-worker-onnx"), FAKE_NATIVE_WORKER);
    write_exec(&native_dir.join("vs-worker-whisper"), FAKE_NATIVE_WORKER);

    let mut cfg = Settings::for_dirs(data_dir, hf_home);
    cfg.drivers_dir = drivers_dir;
    cfg.native_workers_dir = Some(native_dir);
    cfg.ensure_dirs().unwrap();
    // The fake workers never load ONNX Runtime; a placeholder keeps the engine from downloading it.
    let ort_dir = cfg.runtimes_dir().join("onnxruntime");
    fs::create_dir_all(&ort_dir).unwrap();
    fs::write(ort_dir.join("libonnxruntime.so"), b"").unwrap();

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
async fn adapters_import_gate_and_delete_lifecycle() {
    let (tmp, state) = make_state_with_native_drivers().await;
    let app = build_router(state.clone());

    let drvs = app
        .clone()
        .oneshot(
            Request::get("/api/v1/drivers")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(drvs.status(), StatusCode::OK);
    let drvs_json = read_json(drvs).await;
    assert_eq!(drvs_json["drivers"].as_array().unwrap().len(), 2);

    let plugin_dir = tmp.path().join("custom_plugin");
    fs::create_dir_all(&plugin_dir).unwrap();
    fs::write(
        plugin_dir.join("manifest.yaml"),
        "id: custom-demo\nname: Custom Demo\nversion: \"1.0.0\"\ntask: tts\n",
    )
    .unwrap();
    fs::write(plugin_dir.join("adapter.py"), "class Adapter: pass\n").unwrap();

    // Unapproved import rejected
    let denied = app
        .clone()
        .oneshot(
            Request::post("/api/v1/adapters/import")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "source_dir": plugin_dir.to_string_lossy(), "approved": false }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::BAD_REQUEST);

    // Approved import succeeds
    let ok = app
        .clone()
        .oneshot(
            Request::post("/api/v1/adapters/import")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({ "source_dir": plugin_dir.to_string_lossy(), "approved": true }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);

    // Delete custom adapter succeeds
    let del = app
        .oneshot(
            Request::delete("/api/v1/adapters/custom-demo")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del.status(), StatusCode::OK);

    state.queue.stop().await;
    state.db.close().await;
}

#[tokio::test]
async fn voices_tts_stt_openai_and_path_traversal_end_to_end() {
    let (tmp, state) = make_state_with_native_drivers().await;
    let app = build_router(state.clone());

    let onnx_dir = tmp.path().join("m_tts");
    fs::create_dir_all(&onnx_dir).unwrap();
    fs::write(onnx_dir.join("model.onnx"), b"onnx").unwrap();
    let ggml_dir = tmp.path().join("m_stt");
    fs::create_dir_all(&ggml_dir).unwrap();
    fs::write(ggml_dir.join("ggml-tiny.bin"), b"lmgg\x00\x00\x00\x00").unwrap();

    let tts_model = state
        .db
        .insert_model("org/fake-tts", "main", "tts", "fake-tts", &onnx_dir.to_string_lossy(), 100, "ready")
        .await
        .unwrap();
    let stt_model = state
        .db
        .insert_model("org/fake-stt", "main", "stt", "fake-stt", &ggml_dir.to_string_lossy(), 100, "ready")
        .await
        .unwrap();

    // Voice profile + sample upload + static sample serving
    let voice_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/voices")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(json!({ "name": "Demo Voice", "language": "vi" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(voice_resp.status(), StatusCode::OK);
    let voice_id = read_json(voice_resp).await["id"].as_str().unwrap().to_string();

    let boundary = "vs-test-boundary";
    let wav_bytes = build_wav_bytes(16_000, 1600);
    let sample_body = multipart_file_body(boundary, "ref.wav", &wav_bytes, &[("transcript", "alo")]);
    let sample_resp = app
        .clone()
        .oneshot(
            Request::post(format!("/api/v1/voices/{voice_id}/samples"))
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
                .body(Body::from(sample_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sample_resp.status(), StatusCode::OK);
    let sample_url = read_json(sample_resp).await["audio_url"].as_str().unwrap().to_string();

    let sample_get = app
        .clone()
        .oneshot(
            Request::get(&sample_url)
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sample_get.status(), StatusCode::OK);

    // OpenAI /v1/models & /v1/audio/voices
    let oa_models = read_json(
        app.clone()
            .oneshot(Request::get("/v1/models").header(header::HOST, "127.0.0.1:6868").body(Body::empty()).unwrap())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(oa_models["data"].as_array().unwrap().len(), 2);

    let oa_voices = read_json(
        app.clone()
            .oneshot(
                Request::get("/v1/audio/voices?type=cloned")
                    .header(header::HOST, "127.0.0.1:6868")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(oa_voices["voices"].as_array().unwrap().len(), 1);

    // TTS generate -> output WAV -> generations history
    let tts_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/tts/generate")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model_id": tts_model.id,
                        "text": "Xin chào thế giới.",
                        "voice_id": voice_id,
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(tts_resp.status(), StatusCode::OK);
    let tts_json = read_json(tts_resp).await;
    let audio_url = tts_json["audio_url"].as_str().unwrap().to_string();
    assert_eq!(tts_json["sample_rate"], 24000);

    let out_get = app
        .clone()
        .oneshot(Request::get(&audio_url).header(header::HOST, "127.0.0.1:6868").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(out_get.status(), StatusCode::OK);
    assert_eq!(out_get.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");

    // Warm model list_voices returns preset voices directly from native worker
    let mv_json = read_json(
        app.clone()
            .oneshot(
                Request::get(format!("/api/v1/models/{}/voices", tts_model.id))
                    .header(header::HOST, "127.0.0.1:6868")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(mv_json["voices"][0]["id"], "maichi");

    // Path traversal blocked
    let traversal = app
        .clone()
        .oneshot(
            Request::get("/api/v1/outputs/..%2Fstudio.db")
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(traversal.status(), StatusCode::NOT_FOUND);

    // OpenAI /v1/audio/speech (raw WAV)
    let speech = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/speech")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": tts_model.hf_repo_id,
                        "input": "Hello OpenAI compatible!",
                        "response_format": "wav",
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(speech.status(), StatusCode::OK);
    let speech_bytes = speech.into_body().collect().await.unwrap().to_bytes();
    assert!(speech_bytes.starts_with(b"RIFF"));

    // STT transcribe (multipart) -> SRT/VTT
    let stt_body = multipart_file_body(boundary, "clip.wav", &wav_bytes, &[("model_id", &stt_model.id)]);
    let stt_resp = app
        .clone()
        .oneshot(
            Request::post("/api/v1/stt/transcribe")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
                .body(Body::from(stt_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stt_resp.status(), StatusCode::OK);
    let stt_json = read_json(stt_resp).await;
    assert_eq!(stt_json["text"], "xin chao viet nam");
    assert!(stt_json["srt"].as_str().unwrap().contains("00:00:00,000 --> 00:00:01,250"));

    // OpenAI /v1/audio/transcriptions (srt)
    let oa_stt_body = multipart_file_body(
        boundary,
        "clip.wav",
        &wav_bytes,
        &[("model", &stt_model.hf_repo_id), ("response_format", "srt")],
    );
    let oa_stt_resp = app
        .clone()
        .oneshot(
            Request::post("/v1/audio/transcriptions")
                .header(header::HOST, "127.0.0.1:6868")
                .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
                .body(Body::from(oa_stt_body))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(oa_stt_resp.status(), StatusCode::OK);
    let srt_text = String::from_utf8(oa_stt_resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(srt_text.contains("xin chao viet nam"));

    let del_m = app
        .oneshot(
            Request::delete(format!("/api/v1/models/{}", tts_model.id))
                .header(header::HOST, "127.0.0.1:6868")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(del_m.status(), StatusCode::OK);

    state.pool.stop().await;
    state.queue.stop().await;
    state.db.close().await;
}

async fn state_with_tts_model() -> (tempfile::TempDir, Arc<AppState>) {
    let (tmp, state) = make_state_with_native_drivers().await;
    let dir = tmp.path().join("m_tts");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("model.onnx"), b"onnx").unwrap();
    state
        .db
        .insert_model("org/fake-tts", "main", "tts", "fake-tts", &dir.to_string_lossy(), 100, "ready")
        .await
        .unwrap();
    (tmp, state)
}

fn speech_request(input: &str, format: &str) -> Request<Body> {
    let body = json!({
        "model": "org/fake-tts",
        "input": input,
        "response_format": format,
        "stream": true,
    });
    Request::post("/v1/audio/speech")
        .header(header::HOST, "127.0.0.1:6868")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

#[tokio::test]
async fn openai_speech_streams_audio_before_the_job_finishes() {
    let (_tmp, state) = state_with_tts_model().await;
    let app = build_router(state.clone());

    let resp = app.oneshot(speech_request("live", "wav")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-sample-rate"], "24000");
    let mut body = resp.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(&first[..4], b"RIFF");
    assert!(first.len() > 44);
    // The worker is still waiting for this file, so the audio above really came early.
    let outputs = state.settings.read().await.outputs_dir();
    fs::write(outputs.join("release"), b"").unwrap();

    let rest = body.collect().await.unwrap().to_bytes();
    assert_eq!(first.len() + rest.len(), 44 + 2400 * 2);
    assert_eq!(state.db.list_generations(10).await.unwrap().len(), 1);
    state.queue.stop().await;
}

#[tokio::test]
async fn openai_speech_streams_whole_segments_when_worker_cannot() {
    let (_tmp, state) = state_with_tts_model().await;
    let app = build_router(state.clone());

    let resp = app
        .oneshot(speech_request("xin chao [pause 0.5s] viet nam", "pcm"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let audio = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(audio.len(), (2400 + 12_000 + 2400) * 2);
    state.queue.stop().await;
}

#[tokio::test]
async fn openai_speech_stream_reports_failure_before_audio_as_status() {
    let (_tmp, state) = state_with_tts_model().await;
    let resp = build_router(state.clone())
        .oneshot(speech_request("boom", "wav"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(read_json(resp).await["detail"].as_str().unwrap().contains("boom"));
    state.queue.stop().await;
}

#[tokio::test]
async fn openai_speech_without_history_keeps_no_file() {
    let (_tmp, state) = state_with_tts_model().await;
    let app = build_router(state.clone());
    let outputs = state.settings.read().await.outputs_dir();
    let saved_files = || {
        fs::read_dir(&outputs)
            .unwrap()
            .filter(|e| e.as_ref().unwrap().path().extension().is_some_and(|ext| ext == "wav"))
            .count()
    };

    for (save, stream) in [(false, false), (false, true), (true, false)] {
        let body = json!({
            "model": "org/fake-tts",
            "input": "xin chao",
            "response_format": "wav",
            "stream": stream,
            "save_history": save,
        });
        let req = Request::post("/v1/audio/speech")
            .header(header::HOST, "127.0.0.1:6868")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.into_body().collect().await.unwrap().to_bytes().starts_with(b"RIFF"));

        let expected = usize::from(save);
        assert_eq!(state.db.list_generations(10).await.unwrap().len(), expected);
        assert_eq!(saved_files(), expected);
    }
    state.queue.stop().await;
}

#[tokio::test]
async fn tts_streaming_setting_turns_streaming_off() {
    let (_tmp, state) = state_with_tts_model().await;
    let app = build_router(state.clone());
    let patch = Request::patch("/api/v1/settings")
        .header(header::HOST, "127.0.0.1:6868")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(json!({ "tts_streaming": false }).to_string()))
        .unwrap();
    let settings = read_json(app.clone().oneshot(patch).await.unwrap()).await;
    assert_eq!(settings["tts_streaming"], false);
    let saved = state.db.get_all_settings().await.unwrap();
    assert_eq!(saved.get("tts_streaming"), Some(&json!(false)));

    let resp = app.oneshot(speech_request("live", "wav")).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(!resp.headers().contains_key("x-sample-rate"));
    let audio = resp.into_body().collect().await.unwrap().to_bytes();
    // A complete WAV file with its real length.
    assert_eq!(&audio[40..44], &4800_u32.to_le_bytes());
    state.queue.stop().await;
}

#[tokio::test]
async fn model_default_voice_applies_only_when_no_voice_is_requested() {
    let (tmp, state) = state_with_tts_model().await;
    fs::write(
        tmp.path().join("drivers/fake_tts/manifest.yaml"),
        "id: fake-tts\nname: Fake TTS\nversion: \"1.0.0\"\ntask: tts\nruntime: native\nnative_binary: vs-worker-onnx\ncapabilities:\n  voice_cloning: true\n",
    )
    .unwrap();
    let app = build_router(state.clone());
    let model = state.db.get_model_by_repo("org/fake-tts").await.unwrap().unwrap();
    let outputs = state.settings.read().await.outputs_dir();

    let send = |method: &str, uri: String, body: Value| {
        let app = app.clone();
        let req = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::HOST, "127.0.0.1:6868")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        async move {
            let resp = app.oneshot(req).await.unwrap();
            let status = resp.status();
            (status, read_json(resp).await)
        }
    };
    let set_default =
        |voice: Value| send("PUT", format!("/api/v1/models/{}/default-voice", model.id), json!({ "voice_id": voice }));
    // Synthesize and return the parameters the worker received.
    let synthesize = async |voice: Value, extra: Value| {
        let (status, body) = send(
            "POST",
            "/api/v1/tts/generate".into(),
            json!({ "model_id": model.id, "voice_id": voice, "text": "xin chao", "extra_params": extra }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        serde_json::from_slice::<Value>(&fs::read(outputs.join("last_synthesize.json")).unwrap()).unwrap()
    };

    // The first run also loads the worker, which is where this model's voice list comes from.
    let params = synthesize(Value::Null, json!({})).await;
    assert!(params["extra_params"]["preset_voice_id"].is_null());

    assert_eq!(set_default(json!("preset:nobody")).await.0, StatusCode::NOT_FOUND);
    assert_eq!(set_default(json!("no-such-voice")).await.0, StatusCode::NOT_FOUND);
    let (status, body) = set_default(json!("preset:maichi")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["default_voice"], "preset:maichi");
    let (_, listed) = send("GET", "/api/v1/models".into(), json!({})).await;
    assert_eq!(listed["models"][0]["default_voice"], "preset:maichi");

    let params = synthesize(Value::Null, json!({})).await;
    assert_eq!(params["extra_params"]["preset_voice_id"], "maichi");
    let params = synthesize(json!("preset:other"), json!({})).await;
    assert_eq!(params["extra_params"]["preset_voice_id"], "other");
    for blank in [Value::Null, json!("")] {
        let params = synthesize(Value::Null, json!({ "preset_voice_id": blank })).await;
        assert_eq!(params["extra_params"]["preset_voice_id"], "maichi");
    }

    // Dubbing resolves its voices on its own path, for the full run and for replaced cues.
    let dub = json!({
        "default_model_id": model.id,
        "srt_text": "1\n00:00:00,000 --> 00:00:01,000\nxin chao\n",
        "normalize_lufs": null,
    });
    let (status, dubbed) = send("POST", "/api/v1/dubbing/srt".into(), dub).await;
    assert_eq!(status, StatusCode::OK, "{dubbed}");
    let worker_params = || {
        serde_json::from_slice::<Value>(&fs::read(outputs.join("last_synthesize.json")).unwrap()).unwrap()
    };
    assert_eq!(worker_params()["extra_params"]["preset_voice_id"], "maichi");
    fs::remove_file(outputs.join("last_synthesize.json")).unwrap();
    let patch = json!({
        "session_id": dubbed["session_id"],
        "cues": [{ "index": 1, "text": "xin chao lan nua" }],
    });
    let (status, patched) = send("POST", "/api/v1/dubbing/srt/patch".into(), patch).await;
    assert_eq!(status, StatusCode::OK, "{patched}");
    assert_eq!(patched["patched_indices"], json!([1]));
    assert_eq!(worker_params()["extra_params"]["preset_voice_id"], "maichi");

    // Updating the model keeps the choice.
    state
        .db
        .upsert_model(NewModel {
            hf_repo_id: "org/fake-tts",
            revision_sha: "next",
            task_type: "tts",
            driver_id: "fake-tts",
            local_path: &model.local_path,
            size_bytes: 200,
            trust_remote_code_approved: false,
            status: "ready",
            metadata_json: "{}",
        })
        .await
        .unwrap();
    let updated = state.db.get_model(&model.id).await.unwrap().unwrap();
    assert_eq!(updated.default_voice.as_deref(), Some("preset:maichi"));

    // A saved voice needs a sample, and gives way to a voice description.
    let (_, saved) = send("POST", "/api/v1/voices".into(), json!({ "name": "Saved" })).await;
    let saved_id = saved["id"].as_str().unwrap().to_string();
    assert_eq!(set_default(json!(saved_id)).await.0, StatusCode::BAD_REQUEST);
    let sample = tmp.path().join("ref.wav");
    fs::write(&sample, build_wav_bytes(24000, 2400)).unwrap();
    state
        .db
        .insert_voice_sample(&saved_id, &sample.to_string_lossy(), "ref", 0.1)
        .await
        .unwrap();
    assert_eq!(set_default(json!(saved_id)).await.0, StatusCode::OK);
    let params = synthesize(Value::Null, json!({})).await;
    assert_eq!(params["voice_sample_path"], json!(sample.to_string_lossy()));
    let params = synthesize(Value::Null, json!({ "voice_design_prompt": "calm" })).await;
    assert!(params["voice_sample_path"].is_null());

    // Deleting its last sample restores the model's own default.
    let sample_id = state.db.list_voice_samples(&saved_id).await.unwrap()[0].id.clone();
    let uri = format!("/api/v1/voices/{saved_id}/samples/{sample_id}");
    assert_eq!(send("DELETE", uri, json!({})).await.0, StatusCode::OK);
    assert!(state.db.get_model(&model.id).await.unwrap().unwrap().default_voice.is_none());
    assert!(!state.db.set_model_default_voice(&model.id, Some(&saved_id)).await.unwrap());

    fs::write(&sample, build_wav_bytes(24000, 2400)).unwrap();
    state
        .db
        .insert_voice_sample(&saved_id, &sample.to_string_lossy(), "ref", 0.1)
        .await
        .unwrap();
    assert_eq!(set_default(json!(saved_id)).await.0, StatusCode::OK);

    // Deleting the saved voice restores the model's own default.
    let (status, _) = send("DELETE", format!("/api/v1/voices/{saved_id}"), json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert!(state.db.get_model(&model.id).await.unwrap().unwrap().default_voice.is_none());
    let params = synthesize(Value::Null, json!({})).await;
    assert!(params["voice_sample_path"].is_null());

    state.pool.stop().await;
    state.queue.stop().await;
    state.db.close().await;
}
