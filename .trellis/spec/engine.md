# Engine (`packages/studio-engine`)

Rust 2024, Axum 0.8, Tokio, sqlx/SQLite. Điểm vào: `src/main.rs`; router: `src/lib.rs`.

## Bố cục module

- `routes/*` chỉ phân tích request, gọi pipeline, định dạng response. Mỗi file có `router()` và được `merge` trong `build_router`.
- `inference.rs` chứa pipeline TTS/STT dùng chung cho REST, `/v1/*` và MCP. Không viết đường suy luận thứ hai trong route.
- `media.rs` lo text, chia đoạn, tag, WAV, phụ đề; `media_production.rs` lo FFmpeg, timeline, EPUB, M4B, zip.
- `hf/*` lo catalog, kiểm tra repo, tải. `workers/*` lo tiến trình con và pool.
- `AppState` (`state.rs`) là nơi duy nhất giữ trạng thái dùng chung.

## Lỗi

Handler trả `Result<_, AppError>` (`error.rs`), không tự dựng response lỗi. Body luôn là `{"detail": ...}`.

| Biến thể | HTTP | Dùng khi |
|---|---|---|
| `BadRequest` / `NotFound` / `Conflict` | 400 / 404 / 409 | Input sai, thiếu tài nguyên, trùng cổng |
| `Forbidden` / `Unauthorized` | 403 / 401 | Bị chặn bởi loopback, host, origin / sai key |
| `FailedDependency` | 424 | Thiếu model; `detail` là object `code: "missing_models"` để UI mở hộp thoại cài |
| `ClientClosed` | 499 | Người dùng huỷ. UI không ghi thành lỗi |
| `Internal` | 500 | Còn lại |

Release build đặt `panic = "abort"`: một panic làm sập cả engine. Không `unwrap`, và không cắt `&str` theo số byte trên dữ liệu bên ngoài; dùng `chars()`, `ceil_char_boundary` hoặc `split_at_checked`.

## Tắt êm (`main.rs`)

`SIGINT`, `SIGTERM`, `/system/shutdown` và mất tiến trình cha cùng bật `AppState.shutdown` (`watch`). Request đang chạy có thêm 3 giây, dọn job/worker/DB thêm 5 giây; tổng phải dưới 10 giây vì Docker sẽ kill sau đó. Stream không tự kết thúc (như SSE) phải dừng theo `shutdown`, nếu không engine không tắt được.

## Hàng đợi (`queue.rs`)

- Một worker loop chạy tuần tự. Số ưu tiên nhỏ chạy trước, cùng mức thì FIFO: `0` dictation/STT tức thời, `1` tương tác, `2` batch.
- Không ngắt job đang chạy: job `0` vẫn chờ job hiện tại xong.
- Mọi suy luận đi qua `submit`/`submit_with_id`. Tải model dùng `submit_background`, chạy song song, chống trùng bằng `dedupe_key`.
- Trong closure đã xếp hàng, gọi `synthesize_to_wav_unlocked`. Gọi `run_tts_pipeline` từ trong một job sẽ tự khoá, vì nó xếp thêm job rồi chờ.
- Việc dài phải kiểm tra `is_cancelled` giữa các đoạn và báo `update_progress`.
- Trạng thái job chỉ ở bộ nhớ, mất khi engine khởi động lại. Bảng `jobs` có trong schema nhưng chưa được ghi.

## Model pool (`workers/pool.rs`)

- `dual`: mỗi `task_type` một slot. `single`: một slot `shared`. Mặc định `dual` khi VRAM (NVIDIA) hoặc tổng RAM từ 16 GiB, ngược lại `single` (`hardware.rs`).
- Nạp `music`, hoặc yêu cầu `exclusive`, sẽ đuổi mọi slot khác. Nạp model khác sẽ đuổi `music`.
- Trước khi nạp, pool đuổi theo LRU khi RAM ≥ 82% hoặc thiếu chỗ (ước lượng + 1 GiB; `stem`/`svc` + 2 GiB, tối thiểu 8 GiB). Slot `pinned` bị đuổi sau cùng.
- Reaper gỡ model nhàn rỗi (mặc định 300 giây, `0` là tắt nhưng chỉ có hiệu lực đến lần khởi động sau) và đuổi thêm khi RAM ≥ 85%. STT chạy native được `pinned`, giữ lại khi RAM < 75%.
- Worker Python được tái tạo sau 50 đoạn; mọi worker được tái tạo khi RAM ≥ 85% (từ đoạn thứ 5).

## Pipeline TTS

1. Phân giải giọng: `default`, `preset:<model>:<voice>`, UUID, rồi tên. Preset có model riêng thì **thắng** model trong request.
2. Phân giải model và driver, tách tham số riêng (`sentence_pause_sec`, `newline_pause_sec`, `pitch_semitones`...).
3. Chia đoạn theo `resolve_model_chunk_limits`; tag chuẩn được dịch sang cú pháp của từng model.
4. Lấy worker, gọi `synthesize` từng đoạn (timeout 300 giây). Văn bản dài không chỉ định giọng dùng đoạn đầu làm mẫu neo để giữ âm sắc, trừ các driver trong `AUTO_ANCHOR_EXCLUDED_DRIVERS`.
5. Ghép WAV, áp DSP tông giọng (lỗi DSP chỉ cảnh báo), ghi `generations`, xoá file tạm.

Worker báo thành công nhưng không có file WAV là lỗi, không phải kết quả rỗng.

## SQLite (`db.rs`)

- WAL, bật foreign key, tối đa 8 kết nối, 12 bảng. Phiên bản ở `PRAGMA user_version` (hiện là `3`).
- Migration chỉ **thêm cột**: khai báo trong cả `TABLE_STATEMENTS` lẫn `COLUMN_MIGRATIONS` và tăng `CURRENT_SCHEMA_VERSION`. Index tạo sau khi thêm cột. File DB được sao lưu trước khi nâng.
- Engine FastAPI mở cùng file này; cập nhật `services/engine/app/db/` khi đổi schema.

Kiểm chứng: `cargo test --manifest-path packages/studio-engine/Cargo.toml`. Mẫu test tốt: `tests/core_api.rs` (dựng `AppState` tạm và gọi router bằng `oneshot`).
