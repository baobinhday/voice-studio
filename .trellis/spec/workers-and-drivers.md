# Worker, driver và adapter

## Giao thức JSON-RPC 2.0 qua stdio

Mỗi dòng là một JSON. Áp dụng như nhau cho worker Rust và Python.

| Method | Ghi chú |
|---|---|
| `ping` | Xác nhận sẵn sàng: 30 giây (native), 120 giây (Python) |
| `load` | `model_dir`, `device`, `config`; timeout 300 giây |
| `synthesize`, `transcribe` | Kết quả audio ghi ra `output_path`, không trả bytes |
| `generate_music`, `separate_stems`, `convert_voice` | Chỉ worker Python hỗ trợ |
| `list_voices`, `unload`, `shutdown` | |
| `notifications/progress`, `notifications/audio_chunk` | Thông báo một chiều, không có `id` |

- **`synthesize` với `stream: true`** cho phép worker gửi `notifications/audio_chunk` (`pcm_b64` là PCM16 mono). Tổng các đoạn phải trùng với file `output_path`. Worker không hỗ trợ thì bỏ qua; engine sẽ gửi cả segment khi xong. Hiện chỉ VieNeu v3 gửi; bản ONNX chỉ gửi khi `speed` là 1.0, bản q8 gửi ở mọi tốc độ.
- **stdout chỉ dành cho RPC.** Runner Python chuyển `print` sang stderr; worker Rust đổi hướng `fd 1` sang `fd 2` bằng `isolate_rpc_stdout`. Đừng ghi log ra stdout.
- **Lời gọi bị huỷ hoặc quá hạn làm hỏng luồng.** `WorkerProcess::call` đánh dấu `desynced` trước khi ghi và chỉ gỡ khi nhận đúng `id`. Worker `desynced` bị coi là chết và phải thay, không dùng lại.
- Schema ở hai nơi phải khớp: `packages/adapter-sdk/src/voice_studio_sdk/schemas.py` và `packages/native-worker/crates/native-worker-rpc/src/protocol.rs`.

## Môi trường của worker

Engine truyền biến qua `build_sanitized_env` (`workers/runtimes.rs`), dựa trên allowlist `SAFE_ENV_KEYS`. Cần biến mới trong worker thì thêm vào đó. Lưu ý: tiến trình con hiện **vẫn kế thừa** môi trường của engine, vì `WorkerProcess::start` dùng `cmd.envs(...)` mà không gọi `env_clear()`. Đừng coi allowlist là ranh giới bảo mật.

## Manifest

Driver là thư mục có `manifest.yaml` và `adapter.py`. Driver có sẵn ở `services/engine/drivers/`, plugin người dùng ở `<data_dir>/adapters/`.

- `runtime`: `python` (mặc định), `native`, hoặc `hybrid` (ưu tiên native, rơi về Python khi lỗi).
- `version` là khoá của venv: đổi `dependencies` thì **phải tăng `version`**, nếu không máy đã cài sẽ giữ venv cũ. Marker nằm ở `envs/<id>/.provisioned`, có hậu tố `|cuda-v2` hoặc `|rocm-v2` trên máy có GPU tương ứng.
- `dependencies.common` cộng với nhóm accelerator **đầu tiên** khớp phần cứng.
- Không ghim phiên bản, trừ khi upstream gãy. Ví dụ đang có: `tokenizers>=0.20.0,<1`, `av<19`.
- macOS Intel tự động ghim `torch==2.2.2` và `numpy<2` (`adapt_packages_for_hardware`).

## Chọn native hay Python

`resolve_native_binary_for_driver` chỉ chọn native khi định dạng trọng số khớp binary: ONNX → `vs-worker-onnx`, GGUF → `vs-worker-gguf`, GGML Whisper → `vs-worker-whisper`, TinyASR (`.tzf.gz`) → `vs-worker-tinyasr`. Riêng `vieneu-tts` v3 ONNX đi sang `vs-worker-onnx` dù manifest ghi `vs-worker-gguf`, và bản q8 đi sang `vs-worker-vieneu`. Bản q8 không có đường Python.

`NativeRuntimeNeeds::resolve` (`workers/runtimes.rs`) là nơi duy nhất quyết định worker cần ORT, espeak-ng, sea-g2p hay codec MOSS.

### `vs-worker-vieneu`

- Nằm ở `packages/vieneu-worker`, workspace Cargo riêng, để thư viện `vieneu-tts` không kéo theo phiên bản phụ thuộc của các worker khác. Thư viện được ghim theo commit; nâng phiên bản thì thử lại giọng mẫu, nhân bản, streaming và thẻ cảm xúc.
- File q8 nằm chung repo Hugging Face với bản ONNX, mà bảng `models` khoá theo `hf_repo_id`. Vì vậy bản q8 có mã riêng `pnnbao-ump/VieNeu-TTS-v3-Turbo-q8-gguf`, **không tồn tại trên Hugging Face**. Mọi URL gọi Hugging Face phải đi qua `hf_source_repo` (`hf/catalog.rs`), hàm này cũng bỏ hậu tố biến thể như `TelegramMessenger/TinyASR#full`; giao diện có bảng tương ứng `HF_SOURCE_REPOS`.

Driver `hybrid` hiện có: `faster-whisper`, `kokoro`, `supertonic`, `vieneu-tts`, `zerotts`. Chỉ được rơi về Python khi `can_python_adapter_load_format` cho phép; ví dụ Kokoro ONNX không có đường Python.

## Thêm một driver

1. Tạo `services/engine/drivers/<ten>/manifest.yaml` và `adapter.py` có class `Adapter`.
2. Import thư viện ML bên trong `load`, không ở đầu file, để lỗi thiếu thư viện hiện ra qua RPC.
3. Cập nhật `hf/catalog.rs` và `hf/inspector.rs`; thêm giới hạn chia đoạn và tag trong `media.rs` nếu khác mặc định. Đồng bộ `services/engine/app/hf/catalog.py`.
4. Thêm một engine ONNX native: thêm biến thể `OnnxEngine` và hàm `is_*_model_dir` trong `vs-worker-onnx/src/main.rs`. Thứ tự kiểm tra quan trọng vì nhánh cuối là ZeroTTS.
5. Kiểm chứng: `uv run --no-project --with pyyaml python scripts/verify_drivers.py --mode dry-run --os all --driver <id>`.

Mẫu tối thiểu: `packages/adapter-sdk/examples/hello_tts`.
