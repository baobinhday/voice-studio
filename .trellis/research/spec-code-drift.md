# Chỗ lệch giữa tài liệu và code, nghi vấn lỗi

Khảo sát ngày 2026-12-24 trên nhánh `dev`, commit `6d4538b`, phiên bản `1.1.0`. Đây là ghi nhận, **chưa sửa gì trong code**. Xong mục nào thì xoá mục đó; quy tắc bền vững đưa vào `.trellis/spec/`.

## Nghi vấn lỗi

Mục 3 và 6 đã tái hiện trên engine Rust chạy với thư mục dữ liệu tạm. Các mục còn lại chỉ dựa trên đọc code.

| # | Vị trí | Vấn đề | Hậu quả |
|---|---|---|---|
| 1 | `apps/desktop/src-tauri/src/dictation.rs`, nhánh `Err` sau `upload_to_stt` | Giữ `inner.lock()` rồi `await snapshot()`, hàm này khoá lại cùng mutex Tokio | STT lỗi một lần thì dictation treo đến khi mở lại ứng dụng |
| 2 | `packages/studio-engine/src/workers/drivers.rs`, chỗ cắt `stderr[stderr.len() - 1000..]` | Cắt chuỗi theo byte, có thể rơi giữa ký tự UTF-8 | Panic; bản release đặt `panic = "abort"` nên sập engine khi cài venv lỗi |
| 3 | `packages/studio-engine/src/security.rs`, `ALLOWED_ORIGIN_PREFIXES` | So `Origin` bằng `starts_with` | `http://localhost.evil.com` qua được bước kiểm tra Origin. CORS vẫn so khớp chính xác |
| 4 | `packages/studio-engine/src/workers/process.rs`, `cmd.envs(...)` | Không có `env_clear()` | Worker vẫn thấy toàn bộ biến môi trường của engine, kể cả `HF_TOKEN` nếu có; allowlist không có tác dụng cô lập |
| 5 | `packages/mcp-bridge/src/lib.rs`, `VOICE_STUDIO_IDLE_EXIT_SEC=900` | Không engine nào đọc biến này | Engine do bridge đánh thức không tự tắt khi nhàn rỗi |
| 6 | `packages/studio-engine/src/main.rs`, `idle.clamp(30, 86_400)` | API nhận `idle_unload_sec = 0` (không gỡ model) nhưng lúc khởi động lại giá trị lưu bị kẹp về 30 | Người dùng tắt tự gỡ thì sau khi mở lại, model bị gỡ sau 30 giây |
| 7 | `resolve_voice_reference` trong `packages/studio-engine/src/inference.rs` | Tên giọng không khớp trả về rỗng thay vì lỗi | Client API gõ sai tên giọng vẫn nhận audio bằng giọng mặc định, không có cảnh báo |

## Hành vi khác với tài liệu

| Tài liệu nói | Code làm |
|---|---|
| `AGENTS.md`, `SECURITY.md`, một phần `README.md`: engine là FastAPI | Engine chính là Rust `packages/studio-engine`; FastAPI là dự phòng |
| `AGENTS.md`: `Dictation` được ưu tiên cao nhất | Dictation gọi `/api/v1/stt/transcribe`, chạy ở mức `1` như TTS. Mức `0` chỉ có ở `/v1/audio/transcriptions`, MCP và auto-transcribe |
| `AGENTS.md`, `README.md`: loopback bằng ScreenCaptureKit / WASAPI / PipeWire | `cpal`, chọn thiết bị theo tên; macOS cần thiết bị ảo |
| `SECURITY.md`: trọng số không phải safetensors phải được duyệt | Chỉ có nhãn `pickle_warning`, engine không chặn |
| `SECURITY.md`: hỗ trợ `1.0.x` | Phiên bản hiện tại là `1.1.0` |
| `README.md`: Windows có `.msi` | `release.yml` chỉ build NSIS `.exe` |
| `README.md`: danh sách tool MCP | Thiếu `list_expression_tags` (tổng cộng 14) |
| `LICENSE` Apache-2.0 | `Cargo.toml` của `studio-engine` và `native-worker` ghi MIT |

## Rủi ro bảo mật cần quyết định

- `api_keys.secret_key` lưu key dạng rõ để UI hiện nút sao chép; HF token cũng dạng rõ trong bảng `settings`.
- `adapters/import` và các tool MCP `clone_voice`, `transcribe_audio` nhận đường dẫn trên máy chủ mà không chặn client LAN đã có key. Trên bản Docker, client có key cũng gọi được qua cổng web. Đã thử `transcribe_audio` với `/etc/passwd` và `studio.db`: FFmpeg từ chối, không lộ nội dung; file audio/video trong container thì đọc được.

## Kiểm thử

Chạy ngày 2026-12-24 trên Linux x86_64, Python 3.12.3.

| Bộ test | Kết quả |
|---|---|
| `packages/studio-engine` | 78 đạt, **1 fail** |
| `packages/mcp-bridge` | 2 đạt |
| `services/engine` pytest | 143 đạt, **7 fail**, 2 bỏ qua |
| `services/engine` ruff | **21 lỗi** |
| `packages/native-worker`, `src-tauri`, build frontend | Chưa chạy |

- `runtime_provisioner_downloads_and_verifies_ort_and_espeak`: máy chạy có sẵn `libespeak-ng.so.1`, engine dùng luôn bản hệ thống nên không tải; test chỉ tính trường hợp này cho macOS.
- `test_hf_inspector` (2) và `test_vieneu_adapter`: con số cứng đã cũ (20 driver so với 33; VieNeu `1.0.4` so với `1.0.5`).
- `test_kokoro_adapter`: test dùng tên `.dylib`, fail trên Linux.
- `test_pool_queue_worker`: gọi mạng tới repo Hugging Face cần quyền truy cập (401).
- `test_luxtts_adapter` (`torch.__spec__ is None`), `test_omnivoice_instruct` (`_FakeArray` thiếu `ndim`): đối tượng giả không khớp code hoặc thư viện hiện tại; chưa điều tra sâu.

CI (`.github/workflows/ci.yml`) không chạy `packages/studio-engine` và `packages/native-worker`, dù đây là phần được phát hành.
