# PRD: Bản web và Docker

**Status:** Approved
**Topic Path:** `.trellis/research/web-docker/`
**Date:** 2026-12-24

---

## 1. Goal & Context

- **Vấn đề:** Voice Studio hiện chỉ dùng được qua app desktop. Chưa có cách chạy trên máy chủ rồi mở bằng trình duyệt.
- **Kết quả mong muốn:** Người dùng tải file compose mẫu, đặt mật khẩu, chạy `docker compose up -d` và dùng được giao diện như app. Mỗi lần push tag phiên bản, image mới tự được build và đẩy lên GHCR.

---

## 2. Repository Evidence & Current State

**Đã chạy thử** ngày 2026-12-24, trên bản sao tạm của commit `f49c942`:

- Frontend desktop build được ngoài Tauri.
- Một `apps/web` mỏng import `apps/desktop/src/main` build được. Thiếu `@source` thì Tailwind bỏ sót class (CSS 491 KB so với 538 KB).
- `VOICE_STUDIO_HOST=0.0.0.0` khi tắt LAN: request không có key nhưng giả `Host: localhost` vẫn nhận 200.
- Bật LAN kèm `VOICE_STUDIO_API_KEY_HASH`: không key nhận 401, có key nhận 200, `Origin` lạ nhận 403.
- `clear-outputs` và `diagnostics` trả 403 cho client ngoài loopback dù có key.
- `SIGTERM` giết engine ngay, để lại `runtime.json`. `SIGINT` tắt êm, nhưng **treo khi còn kết nối SSE** (chờ 12 giây vẫn sống, đóng SSE mới thoát).

**Đọc từ code:**

- Engine chính là Rust `packages/studio-engine`; FastAPI là dự phòng (`.trellis/spec/architecture.md`).
- `apps/desktop/src/lib/api.ts` có `isTauriRuntime()` và nhánh trình duyệt cho tải file, mở link, gọi API. `DEFAULT_ENGINE_URL` đang cố định `http://127.0.0.1:6868`.
- Lồng tiếng video gửi `video_path` trên máy; `dub_srt` chặn client ngoài loopback.
- `IntegrationsPage.tsx` ưu tiên `lan_url`; trong Docker đó sẽ là IP nội bộ của container.
- Engine cho phép giá trị `lan_mode`, `hf_home` lưu trong DB ghi đè biến môi trường.
- Engine chỉ tải ONNX Runtime bản CPU; `whisper-rs`, `llama-cpp-2` trên Linux không bật CUDA. Driver Python tự chọn CUDA nếu có `nvidia-smi`.
- Bảy driver cài package từ `git+https`, nên image cần `git`.
- `sea-g2p` trong `runtime_downloader.rs` không có bản Linux ARM64.

**Chưa kiểm chứng:** build Docker image, native worker trong container, GPU, từng tính năng trên trình duyệt.

---

## 3. Requirements

### 3.1. Functional Requirements

- **REQ-1 Giao diện chung:** `apps/web` dùng lại mã UI của `apps/desktop/src`, không sao chép. Sửa UI một lần, cả hai bản cùng đổi.
- **REQ-2 Cùng domain:** Trình duyệt chỉ gọi địa chỉ đang mở; web proxy sang engine.
- **REQ-3 Tính năng dùng được trên web:** TTS, hội thoại, audiobook, nhạc, timeline, giọng nói (gồm ghi mic), STT, kho model, lồng tiếng SRT, API/MCP.
- **REQ-4 Lồng tiếng video:** Chọn video trong trình duyệt, có tiến độ tải lên, tối đa 2 GiB, ghi thẳng ra đĩa thay vì giữ cả file trong RAM. File tạm tự xoá sau 24 giờ.
- **REQ-5 Ghi âm để chép lời:** Trang STT trên web có nút ghi mic rồi chép lời, thay cho dictation toàn hệ thống.
- **REQ-6 Xuất hàng loạt:** Web dùng tải ZIP đã có; không hiện nút lưu vào thư mục.
- **REQ-7 Ẩn phần chỉ có ở desktop:** phím tắt dictation, thu âm hệ thống, mở thư mục, khởi động lại engine, quyền macOS, nhập plugin bằng đường dẫn.
- **REQ-8 Server mode:** Khi chạy Docker, người dùng không đổi được LAN, cổng và `HF_HOME` từ giao diện lẫn API. Xoá output và chẩn đoán hoạt động.
- **REQ-9 Đăng nhập:** Một tài khoản chung ở nginx, đăng nhập bằng trang trong app, có nút đăng xuất. Thiếu mật khẩu hoặc API key thì container dừng với thông báo rõ ràng.
- **REQ-10 API cho client ngoài:** `/v1/*` và `/mcp` nhận Bearer API key, không qua mật khẩu web.
- **REQ-11 Compose mẫu:** `docker-compose.yml`, `docker-compose.gpu.yml`, `.env.example` và hướng dẫn ngắn.
- **REQ-12 Tự động build:** Push tag `v*.*.*` build cả hai image và đẩy lên GHCR với tag phiên bản và `latest`. Chạy tay thì chỉ build thử, không đẩy.

### 3.2. Non-Functional Requirements

- **Bảo mật:** Cổng engine không mở ra host. API key không xuất hiện ở trình duyệt, log hay môi trường của worker. Kiểm tra `Origin` tại nginx để chặn CSRF. Compose mặc định chỉ mở ở `127.0.0.1`.
- **Dữ liệu:** Tạo lại container không mất DB, giọng, output, model hay venv.
- **Tương thích:** Desktop giữ nguyên hành vi khi không bật server mode. API chỉ thêm trường.
- **Vận hành:** `docker stop` tắt êm trong 10 giây, kể cả khi trang web đang mở.
- **UI:** Đủ 6 trạng thái bắt buộc, chuỗi mới có ở cả 7 ngôn ngữ của desktop. Bản web chỉ có tiếng Anh và tiếng Việt (chốt 2026-12-24).

---

## 4. Scope Boundaries

### In-Scope

- Bản web, thay đổi engine cần cho web, hai image `linux/amd64` và `linux/arm64`, compose CPU và NVIDIA, workflow phát hành.

### ❌ Out-of-Scope

- Tài khoản riêng, phân quyền, tách dữ liệu theo người dùng. Mọi người đăng nhập dùng chung dữ liệu.
- Dictation toàn hệ thống, tự dán, thu âm hệ thống trên web.
- Cấp chứng chỉ HTTPS. Mic trên domain thật cần reverse proxy HTTPS do người dùng đặt phía trước.
- ROCm, CUDA cho native worker.
- Triển khai lên cloud, Kubernetes.
- Bổ sung endpoint mới vào engine FastAPI dự phòng (image không chứa engine này).

---

## 5. Acceptance Criteria

- **AC-1:** Với `.env` đã điền, `docker compose up -d` đưa cả hai service về `healthy`; mở `http://localhost:8080` phải đăng nhập rồi mới thấy giao diện.
- **AC-2:** Thiếu `WEB_PASSWORD` hoặc `ENGINE_API_KEY` thì stack không khởi động và báo tên biến còn thiếu.
- **AC-3:** Không truy cập được cổng `6868` từ host. API không mật khẩu trả 401. Request có `Origin` khác domain trả 403.
- **AC-4:** Từ giao diện web, cài một model nhẹ rồi tạo TTS, nghe, tải file; chép lời một file; ghi mic trên `localhost` và chép lời.
- **AC-5:** Tải một video lên, lồng tiếng từ SRT và tải về MP4. File sai định dạng hoặc quá 2 GiB bị từ chối với thông báo dễ hiểu.
- **AC-6:** Khi upload video 1 GiB, RAM của engine tăng dưới 100 MiB.
- **AC-7:** Tiến độ tải model và job cập nhật trực tiếp; một request suy luận dài 10 phút không bị proxy ngắt.
- **AC-8:** `docker compose down` rồi `up` vẫn còn giọng, lịch sử, model và venv; driver Python đã cài chạy lại mà không cài lại.
- **AC-9:** `docker compose stop` khi trang web đang mở kết thúc trong 10 giây, engine thoát mã 0.
- **AC-10:** Không đổi được LAN, cổng, `HF_HOME` qua UI hay API; xoá output và chẩn đoán chạy được.
- **AC-11:** `/v1/audio/speech` và `/mcp` gọi được bằng Bearer key qua cổng web, thiếu key trả 401.
- **AC-12:** Desktop build được, test engine không có lỗi mới so với kết quả trong `spec-code-drift.md`.
- **AC-13:** Workflow chạy tay build được cả hai image. Khi push tag, GHCR có `X.Y.Z`, `X.Y` và `latest`.
- **AC-14:** Trên máy có NVIDIA Container Toolkit, thêm `docker-compose.gpu.yml` thì trang hệ thống nhận CUDA.

AC-14 cần máy có GPU NVIDIA; máy phát triển hiện tại không có `nvidia-smi`.

---

## 6. Key Decisions & User Consensus

| Date | Question / Decision Needed | Chosen Resolution | Rationale |
| :--- | :--- | :--- | :--- |
| 2026-12-24 | Làm bản web theo hướng nào | `apps/web` dùng chung UI, engine Rust, hai image | Người dùng đồng ý; tránh hai bản UI lệch nhau |
| 2026-12-24 | Đăng nhập | Một mật khẩu chung ở nginx | Người dùng đồng ý; app không có khái niệm tài khoản |
| 2026-12-24 | Nền tảng image | Chỉ `linux/amd64` | `sea-g2p` thiếu bản Linux ARM64 |
| 2026-12-25 | Thêm `linux/arm64` | Tự build `sea-g2p` từ mã nguồn, build trên runner ARM | Người dùng yêu cầu; thay quyết định chỉ `linux/amd64` |
| 2026-12-24 | Giới hạn video 2 GiB, xoá sau 24 giờ | Người dùng duyệt cùng PRD | Đủ cho video thông thường, tránh đầy ổ đĩa |
