# Bảo mật

Mô hình tin cậy: người dùng trên máy cục bộ được tin; trang web, máy trong LAN, repo Hugging Face và file tải lên thì không.

## Mạng (`packages/studio-engine/src/security.rs`)

- Mặc định bind `127.0.0.1`. Khi tắt LAN, middleware chỉ nhận `Host` là loopback để chống DNS rebinding.
- Bật LAN qua API cần ít nhất một API key. Thu hồi key cuối cùng thì LAN tự tắt.
- Ở chế độ LAN, request không phải loopback bắt buộc có `Authorization: Bearer`. Request loopback không cần key.
- `Origin` nếu có phải thuộc danh sách cho phép. `/health` không qua kiểm tra.
- So khớp key bằng hash SHA-256 với so sánh thời gian hằng.

## Endpoint nhận đường dẫn trên máy

Endpoint đọc file theo đường dẫn client gửi phải chặn client ngoài loopback bằng `ConnectInfo`, `canonicalize`, kiểm tra là file và kiểm tra phần mở rộng. Mẫu: `transcribe_stt_local_path` (`routes/inference.rs`), `dub_srt` (`routes/production.rs`). `system/shutdown` và `system/clear-outputs` cũng chỉ cho loopback.

File đầu ra lấy theo tên, không theo đường dẫn: dùng `resolve_output_child` (`media_production.rs`).

## Mã và trọng số từ bên ngoài

- Repo có file `.py` hoặc `auto_map` cần `trust_remote_code_approved` trước khi **tải, cập nhật**; cờ được lưu theo model và truyền vào `load`.
- Repo chỉ có trọng số pickle nhận nhãn `pickle_warning`. Hiện đây là cảnh báo trên giao diện, chưa chặn ở engine.
- Nhập plugin cần `approved: true`, `id` khớp `^[a-z0-9][a-z0-9_-]{1,62}$`, không được đè driver có sẵn; symlink bị bỏ qua khi chép.
- Phê duyệt luôn do người dùng. MCP không có đường duyệt.

## File nén và sách

EPUB tối đa 25 MiB khi tải lên và 100 MiB khi giải nén. Thành phần zip/tar phải qua kiểm tra đường dẫn an toàn (`is_safe_zip_member`, `safe_rel_path`).

## Bí mật và chẩn đoán

- `GET /settings` chỉ trả `hf_token_configured`, không trả token.
- Báo cáo chẩn đoán phải che thư mục người dùng và token `hf_...` (`routes/system.rs`).
- API key và HF token hiện lưu dạng rõ trong `studio.db`. Không đính kèm file này vào báo lỗi.

## IPC desktop

`engine_http_request` chỉ nhận path tương đối an toàn và URL loopback; `open_external_url` có kiểm tra URL. Command mới nhận path hoặc URL phải kiểm tra tương tự và có test trong `src-tauri/src/lib.rs`.
