# Kiến trúc và ranh giới tầng

## Các tiến trình lúc chạy

```text
Tauri shell (Rust)  ── spawn, /health ──►  voice-studio-engine (Rust/Axum, 127.0.0.1:6868)
  └─ WebView (React) ── HTTP + SSE ─────►      │
MCP client ── stdio ─► voice-studio-mcp ─HTTP─►│  /mcp
OpenAI client ── HTTP ────────────────────────►│  /v1/*
                                               ├─ JSON-RPC stdio ─► vs-worker-onnx | -gguf | -whisper | -vieneu
                                               ├─ JSON-RPC stdio ─► Python adapter (venv `uv` riêng từng driver)
                                               └─ subprocess ─────► ffmpeg / ffprobe
```

Bản Docker thay Tauri shell bằng nginx; engine chạy ở **server mode** và không mở cổng ra máy chủ:

```text
Trình duyệt / client API ──► nginx (mật khẩu, chặn Origin lạ, file tĩnh) ──► voice-studio-engine (server mode)
```

## Mỗi thư mục sở hữu gì

| Đường dẫn | Sở hữu | Không được làm |
|---|---|---|
| `apps/desktop/src-tauri` | Hotkey, dictation, thu âm, tray, hộp thoại file, vòng đời sidecar | Suy luận ML, DSP/FFmpeg |
| `apps/desktop/src` | UI, preview timeline bằng Web Audio | DSP nặng trên main thread |
| `apps/web` | Điểm vào Vite cho trình duyệt, image nginx | Chứa tính năng hoặc bản sao UI: mọi UI nằm ở `apps/desktop/src` |
| `packages/studio-engine` | **Engine chính**: HTTP, hàng đợi, model pool, SQLite, Hugging Face, MCP, gọi FFmpeg | Nạp thư viện ML vào tiến trình engine |
| `packages/native-worker` | Suy luận ONNX, GGUF, Whisper bằng Rust | Biết về HTTP, DB hay hàng đợi |
| `services/engine/drivers` | Adapter Python + `manifest.yaml`, dùng chung cho cả hai engine | Import lẫn nhau giữa các driver |
| `services/engine/app` | Engine FastAPI, là đường **dự phòng** | Trở thành nơi duy nhất có một tính năng |
| `packages/adapter-sdk` | Schema và runner JSON-RPC phía Python | Phụ thuộc vào engine |
| `packages/mcp-bridge` | Cầu `stdio` → `/mcp`, đánh thức engine | Chứa logic nghiệp vụ |

## Quy tắc

1. **Engine Rust là đường chạy mặc định.** Desktop và MCP bridge cùng tìm `voice-studio-engine` trước; chỉ rơi về FastAPI khi không thấy binary hoặc khi `VOICE_STUDIO_ENGINE_BACKEND=python`. Tính năng mới phải có ở engine Rust.
   Nguồn: `resolve_rust_engine_bin_from` trong `apps/desktop/src-tauri/src/sidecar.rs`, `resolve_rust_engine_bin` trong `packages/mcp-bridge/src/lib.rs`.
2. **Hai engine dùng chung dữ liệu và hợp đồng.** Cùng `studio.db`, cùng `services/engine/drivers`, cùng dạng lỗi `{"detail": ...}`. Đổi schema DB, manifest hoặc response thì kiểm tra cả hai phía.
3. **Không import `torch`, `mlx`, `onnxruntime`, `llama_cpp`, `transformers` vào tiến trình engine.** Model chỉ sống trong worker con. Worker chết không được kéo engine chết theo.
4. **`packages/studio-engine` và `packages/native-worker` là Cargo workspace riêng**, không nằm trong workspace gốc (`Cargo.toml` gốc chỉ có `src-tauri` và `mcp-bridge`). Lệnh `cargo` phải kèm `--manifest-path`.
5. **Dữ liệu người dùng nằm ngoài repo**, dưới `~/.voice-studio` (đổi bằng `VOICE_STUDIO_DATA_DIR`); trọng số model nằm ở `HF_HOME`.

## Thư mục dữ liệu

| Đường dẫn trong data dir | Nội dung |
|---|---|
| `studio.db`, `backups/` | SQLite và tối đa 3 bản sao lưu trước migration |
| `voices/`, `outputs/` | Mẫu giọng; audio, video, zip đã tạo |
| `uploads/` | Video client tải lên để lồng tiếng; tự xoá sau 24 giờ không dùng |
| `envs/<driver-id>/` | venv `uv` của từng driver |
| `runtimes/` | ONNX Runtime, eSpeak NG, sea-g2p, codec MOSS tải theo nhu cầu |
| `adapters/<id>/` | Plugin người dùng nhập |
| `network.json` | `lan_mode`, `port` **mong muốn**; sidecar và bridge đọc lúc khởi động |
| `runtime.json` | `host`, `port`, `pid` **đang chạy**; bị xoá khi engine tắt êm |
| `engine.log` | stdout/stderr của lần chạy gần nhất từ desktop (ghi đè mỗi lần) |

Trong Docker, data dir là `/data/studio`; `HOME=/data` để Python do `uv` tải nằm cùng volume với các venv trỏ tới nó.

Nguồn: `packages/studio-engine/src/config.rs`, `packages/studio-engine/src/db.rs`, `apps/desktop/src-tauri/src/sidecar.rs`.
