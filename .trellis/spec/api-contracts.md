# Hợp đồng API

Engine phục vụ ba bề mặt trên một cổng: `/api/v1/*` (native), `/v1/*` (tương thích OpenAI), `/mcp`. `GET /health` trả `service: "voice-studio-engine"`; desktop và bridge dùng chuỗi này để nhận diện, không đổi.

## Quy ước chung

- JSON dùng `snake_case`; lỗi là `{"detail": string | object}`.
- Giới hạn body 512 MiB (`lib.rs`); riêng `/api/v1/dubbing/video` nhận video 2 GiB và ghi thẳng ra đĩa.
- Model nhận UUID nội bộ hoặc `org/repo` của Hugging Face; bỏ trống thì lấy model mới cài nhất của task.
- Request không chỉ định giọng (hoặc giọng không nhận ra) dùng `default_voice` của model, đặt bằng `PUT /api/v1/models/{id}/default-voice` với `{"voice_id": "preset:<vid>" | "<id giọng đã lưu>" | null}`. Giọng đã lưu bị bỏ qua khi request có `voice_design_prompt`. `is_default` của từng giọng vẫn là mặc định gốc do model khai báo.
- Audio trả qua `audio_url` = `/api/v1/outputs/<filename>`. Client không tự ghép đường dẫn hệ thống.
- `speed` bị kẹp về 0.5–2.0.
- Endpoint suy luận chờ xong job rồi mới trả lời (trừ `/v1/audio/speech` với `stream: true`); theo dõi tiến độ qua SSE.

## Nhóm route

| File trong `src/routes/` | Tiền tố |
|---|---|
| `system.rs` | `/health`, `/api/v1/system/*`, `/api/v1/events`, `/api/v1/jobs*`, `/api/v1/models/*unload*` |
| `settings.rs` | `/api/v1/settings`, `/api/v1/api-keys*` |
| `adapters.rs` | `/api/v1/drivers`, `/api/v1/adapters*` |
| `hf.rs`, `models.rs` | `/api/v1/hf/*`, `/api/v1/models*` |
| `voices.rs` | `/api/v1/voices*` |
| `inference.rs` | `/api/v1/tts/*`, `/api/v1/stt/*`, `/api/v1/generations*`, `/api/v1/outputs/{filename}` |
| `production.rs` | `/api/v1/tts/dialogue`, `/api/v1/dubbing/*`, `/api/v1/batch`, `/api/v1/audiobook/*` |
| `timeline.rs`, `music.rs` | `/api/v1/projects*`, `/api/v1/music/*` |
| `openai.rs`, `mcp.rs` | `/v1/*`, `/mcp` |

## Video từ client không ở cùng máy

`POST /api/v1/dubbing/video` (multipart `file`) trả `video_upload_id`. Dùng id đó cho `POST /api/v1/dubbing/srt` hoặc `POST /api/v1/stt/transcribe` (thay cho `file`). `video_path` chỉ dành cho loopback; gửi cả hai thì 400. Id hết hạn sau 24 giờ không dùng và trả 404.

## Server mode

`GET /settings` có `server_mode`. Khi bật, `PATCH /settings` chứa `lan_mode`, `port` hoặc `hf_home` trả 400, và `lan_url` luôn rỗng.

## Tương thích OpenAI

- `POST /v1/audio/speech`: `response_format` là `mp3` (mặc định), `opus`, `aac`, `flac`, `wav`, `pcm`. Mặc định trả bytes khi đã tạo xong.
  - `stream: true` với `wav` hoặc `pcm` gửi audio dần, kèm header `X-Sample-Rate`; WAV có độ dài `0xFFFFFFFF`. Định dạng khác bỏ qua `stream`.
  - Lỗi trước đoạn audio đầu tiên trả mã HTTP bình thường; lỗi sau đó ngắt body. Client ngắt kết nối thì job dừng ở ranh giới segment, không huỷ giữa lời gọi worker vì sẽ phải nạp lại model.
  - Setting `tts_streaming` (mặc định bật) tắt tính năng này: request `stream: true` vẫn chạy nhưng nhận audio trọn vẹn.
  - `save_history` (mặc định `true`): khi `false`, không ghi lịch sử và xoá file WAV sau khi đọc xong, kể cả khi client đã ngắt kết nối.
- `POST /v1/audio/transcriptions`: multipart; `response_format` là `json`, `text`, `srt`, `vtt`, `verbose_json`.
- `GET /v1/audio/voices` là phần mở rộng, không có trong API của OpenAI. Khi có `model`, giọng mẫu trả về là đúng danh sách của `GET /api/v1/models/{id}/voices`; dòng cũ mà model không còn cung cấp vẫn nằm trong cơ sở dữ liệu nhưng không được liệt kê.

## MCP

- Streamable HTTP không trạng thái: chỉ `POST /mcp`; `GET` trả 405. Hỗ trợ `initialize`, `ping`, `tools/list`, `tools/call`.
- 14 tool khai báo trong `mcp_tools_schema()`; thêm tool phải sửa cả schema lẫn `call_tool`.
- Lỗi của tool trả `isError: true` trong result; lỗi JSON-RPC chỉ dành cho request sai.
- `install_hf_model` không nhận cờ phê duyệt remote code. Giữ nguyên: agent không được tự duyệt thay người dùng.

## SSE (`GET /api/v1/events`)

Payload: `{"type", "timestamp", "data"}`, tên event trùng `type`. Các event: `connected`, `job.status`, `pool.status`, `model.loading`, `download.progress`, `runtime.progress`, `worker.audio_chunk`. Bus giữ 256 event; client chậm sẽ mất event, nên SSE là tín hiệu làm mới chứ không phải nguồn dữ liệu duy nhất.

## Khi đổi hợp đồng

Sửa cùng lúc: route Rust, bản FastAPI tương ứng (trừ upload video, server mode, stream giọng nói và model VieNeu v3 Turbo Q8, chỉ có ở engine Rust), kiểu TypeScript trong `apps/desktop/src/lib/api.ts`, tài liệu trong ứng dụng `apps/desktop/src/features/integrations/apiDocsData.ts`, và test trong `packages/studio-engine/tests/`. Chỉ thêm trường; không đổi nghĩa trường đã có.
