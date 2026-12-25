# Technical Design: Bản web và Docker

**Status:** Approved
**Topic Path:** `.trellis/research/web-docker/`
**PRD Reference:** [prd.md](./prd.md)

---

## 1. Architecture & Component Boundaries

```text
Trình duyệt ─ cookie phiên ─► web (nginx :8080)
                                ├─ /              → file tĩnh từ apps/web
                                └─ /api/v1/*      → engine:6868, nginx gắn Bearer nội bộ
Client OpenAI / MCP ─ Bearer ─► web
                                └─ /v1/*, /mcp    → engine:6868, giữ Bearer của client
                                                      │ mạng nội bộ compose
                              engine (Rust) ──► worker native | adapter Python | ffmpeg
                                                └─ volume /data
```

| Phần | Thay đổi |
|---|---|
| `apps/web/` (mới) | `index.html`, `main.tsx`, `vite.config.mts`, `Dockerfile`, cấu hình nginx. Không chứa tính năng |
| `apps/desktop/src` | Tiếp tục là nguồn UI duy nhất; thêm nhánh cho web và server mode |
| `packages/studio-engine` | Server mode, upload video, `SIGTERM`, đóng SSE khi tắt; `Dockerfile` và entrypoint |
| Gốc repo | `docker-compose.yml`, `docker-compose.gpu.yml`, `.env.example`, `.dockerignore` |
| `.github/workflows/docker.yml` (mới) | Build và đẩy image, độc lập với `release.yml` |

---

## 2. Contracts & Interfaces

### 2.1. Server mode (engine)

Biến mới `VOICE_STUDIO_SERVER_MODE=true`. Mặc định tắt, nên desktop không đổi. Khi bật:

| Điểm | Hành vi |
|---|---|
| Khởi động | Bắt buộc có `VOICE_STUDIO_API_KEY_HASH`, nếu không thì thoát với lỗi rõ ràng |
| Mạng | Luôn bật LAN mode và bind `0.0.0.0`; bỏ qua `lan_mode`, `port`, `hf_home` lưu trong DB |
| `PATCH /settings` | Có `lan_mode`, `port` hoặc `hf_home` thì trả 400 |
| `GET /settings` | Thêm `server_mode: bool` |
| Thu hồi API key | Không bao giờ tự tắt LAN mode |
| `clear-outputs`, `diagnostics` | Cho phép client đã qua Bearer |
| `system/shutdown`, `stt/transcribe-path`, `video_path` | Vẫn chỉ cho loopback |

Hash truyền từ môi trường không nằm trong DB nên giao diện không thu hồi được key nội bộ.

### 2.2. Upload video

```text
POST /api/v1/dubbing/video        multipart, field "file"
→ 200 { "video_upload_id": "<uuid>.mp4", "name": "clip.mp4", "size": 123 }
→ 400 sai định dạng hoặc thiếu file; 413 quá 2 GiB
```

- Đọc từng chunk và ghi vào `<data_dir>/uploads/`. Route này có giới hạn body riêng, các route khác giữ 512 MiB.
- Kiểm tra đuôi file bằng `VIDEO_MEDIA_EXTENSIONS` có sẵn. Tên trên đĩa do server sinh. Lỗi giữa chừng thì xoá file dở.
- `SrtDubRequest` thêm `video_upload_id: Option<String>`; phân giải bằng `resolve_output_child` với gốc `uploads/`. Gửi cùng `video_path` thì trả 400.
- Dọn file quá 24 giờ lúc khởi động và trước mỗi lần upload. `clear-outputs` không đụng `uploads/`, để không xoá video đang chờ lồng tiếng.

### 2.3. Tắt êm

Bắt cả `SIGINT` và `SIGTERM`. `stream_events` kết thúc luồng khi nhận tín hiệu tắt, vì axum chờ mọi kết nối đóng. `Notify::notify_waiters` không lưu tín hiệu cho bên đăng ký muộn, nên dùng `tokio::sync::watch` cho trạng thái tắt. Request còn chạy có thêm 3 giây, dọn job, worker và DB có thêm 5 giây; tổng thấp hơn 10 giây Docker chờ trước khi kill.

### 2.4. Frontend

```typescript
// Vite thay biến này lúc build; desktop không đặt nên giữ URL cũ
export const DEFAULT_ENGINE_URL =
  import.meta.env.VITE_WEB_APP === "true" ? window.location.origin : "http://127.0.0.1:6868";

export interface LocalVideoFile { /* trường hiện có */ uploadId?: string }
```

- `isTauriRuntime()` quyết định tính năng hệ điều hành; `server_mode` quyết định phần mạng và lưu trữ. Không suy ra cái này từ cái kia.
- `IntegrationsPage` dùng địa chỉ đang mở khi `server_mode`, không dùng `lan_url`.
- Upload video dùng `XMLHttpRequest` vì `fetch` không báo tiến độ tải lên.
- `getUserMedia` không tồn tại ngoài HTTPS/`localhost`: hiện lời giải thích thay vì lỗi thô.
- CSS desktop khai báo `@import "tailwindcss" source("..")`, nên `apps/web` không cần file CSS riêng và sinh ra CSS giống hệt desktop.
- Bản web chỉ có tiếng Anh và tiếng Việt; build bỏ 5 bộ chuỗi còn lại. Desktop giữ đủ 7 ngôn ngữ.
- `POST /api/v1/stt/transcribe` nhận `video_upload_id` thay cho `file`, để tạo SRT từ video đã upload mà không gửi lại (đường gửi file giới hạn 512 MB và nạp cả file vào RAM).
- Clipboard, `crypto.randomUUID` và mic chỉ có ở HTTPS/`localhost`; dùng `lib/webCompat.ts` thay vì gọi trực tiếp.
- Dev: `apps/web` dùng Vite proxy sang `127.0.0.1:6868`.

### 2.5. nginx

- Trang đăng nhập trong app thay Basic Auth (2026-12-25). `auth.js` (njs, có sẵn trong image nginx) kiểm tra mật khẩu và ký cookie; `/health` và `/api/v1/` cần cookie, file giao diện thì không. Chọn cách này thay vì để engine giữ phiên: engine, `.env` và compose của người dùng không phải đổi.
- `/api/v1/` cũng nhận `Authorization: Bearer <key>`: nginx chuyển nguyên header và engine kiểm tra key. Không có Bearer thì phải có cookie hợp lệ, nginx mới gắn key nội bộ; còn lại trả 401.
- Proxy đặt lại `Host`, xoá `Origin`. Vì thế nginx phải tự kiểm tra: có `Origin` mà host khác `$http_host` thì trả 403, áp dụng cho mọi location có proxy.
- `proxy_buffering off` và `proxy_request_buffering off`; `proxy_read_timeout` 6 giờ vì endpoint suy luận chờ xong job mới trả lời.
- `client_max_body_size` nhỉnh hơn 2 GiB một chút để phần bao multipart không bị chặn; engine giữ giới hạn chính xác.
- `/healthz` không cần đăng nhập, chỉ trả trạng thái nginx.
- Upstream dùng `resolve`, nên tạo lại container engine (đổi IP) không cần khởi động lại web.
- Entrypoint kiểm tra biến bắt buộc và tạo cấu hình, không ghi secret ra log.

### 2.6. Image và compose

**`voice-studio-engine`:** nhiều stage: Rust build engine và 3 native worker, rồi runtime Debian slim có `ffmpeg`, `git`, `uv`, `espeak-ng`, `libsndfile1`, `libgomp1`, và `g++`, `make` cho driver Python phải biên dịch. Chạy bằng user thường.

- Copy `services/engine/drivers` và `packages/adapter-sdk`; đặt `VOICE_STUDIO_DRIVERS_DIR`, `VOICE_STUDIO_SDK_DIR`, `VOICE_STUDIO_NATIVE_WORKERS_DIR`.
- `HOME=/data`, `VOICE_STUDIO_DATA_DIR=/data/studio`, `HF_HOME=/data/huggingface`. Python do `uv` tải phải nằm trong volume, nếu không venv sẽ trỏ tới đường dẫn đã mất khi tạo lại container.
- Entrypoint băm `ENGINE_API_KEY` bằng SHA-256, `unset` bản rõ rồi `exec tini` chạy engine. Cần thiết vì worker thừa hưởng môi trường của engine. Không dùng `init: true` của Docker: tiến trình đó giữ key bản rõ và worker cùng user đọc được qua `/proc/1/environ`.
- `whisper.cpp` mặc định biên dịch theo CPU máy build, nên image có thể chết trên CPU khác. Dockerfile đặt `GGML_NATIVE=OFF` và cố định AVX2/FMA/F16C/BMI2: Whisper và GGUF cần CPU từ Intel Haswell hoặc AMD Zen trở lên. Trên ARM64 các cờ x86 bị bỏ qua, mức nền là ARMv8-A.
- `sea-g2p` chỉ có thư viện C dựng sẵn cho Linux x64, nên stage `g2p-build` tự build từ commit của bản v0.13.0 cho cả hai kiến trúc.

**`voice-studio-web`:** stage Node build `apps/web`, stage nginx phục vụ ở cổng 8080 bằng user `nginx`. Đặt `STOPSIGNAL SIGTERM`, vì `SIGQUIT` mặc định chờ SSE của trang đang mở và bị Docker kill sau 10 giây.

**Compose:** tên image `ghcr.io/baobinhday/voice-studio-{web,engine}`, phiên bản lấy từ `VOICE_STUDIO_VERSION`. Engine chỉ `expose`, có volume `voice-studio-data`; healthcheck nằm trong image. Web mở `${WEB_BIND:-127.0.0.1}:${WEB_PORT:-8080}`. Biến bắt buộc dùng cú pháp `${VAR:?thông báo}`.

### 2.7. Workflow

- Trigger: tag `v*.*.*` và `workflow_dispatch`. Matrix hai image × hai kiến trúc (`linux/amd64`, `linux/arm64`), mỗi bản build trên runner cùng kiến trúc và đẩy theo digest; job `publish` gắn tag chung khi cả bốn bản xong. Không dùng cache: mỗi release đổi phiên bản trong `Cargo.toml` nên phần Rust luôn phải build lại, và cache của tag này không dùng được cho tag khác.
- Quyền tối thiểu: `contents: read`, `packages: write`. Đăng nhập GHCR bằng `GITHUB_TOKEN`.
- Chỉ đẩy khi ref là tag. Tag prerelease không cập nhật `latest`.

---

## 3. Alternatives Considered & Trade-offs

### Option A: `apps/web` mỏng import UI desktop (CHOSEN)

- **Vì sao:** một nguồn UI, thay đổi nhỏ, đã build thử thành công.
- **Đánh đổi:** `apps/web` phụ thuộc `node_modules` của desktop và có nhánh theo nền tảng trong UI.

### Option B: Tách UI thành `packages/studio-ui` (REJECTED)

- **Lý lẽ mạnh nhất:** ranh giới sạch nhất, web không phụ thuộc thư mục tên "desktop".
- **Vì sao loại:** phải di chuyển gần như toàn bộ frontend, làm khó các nhánh đang mở mà chưa thêm giá trị cho người dùng. Có thể làm sau.

### Option C: Sao chép UI sang `apps/web` (REJECTED)

- **Lý lẽ mạnh nhất:** web tự do thay đổi, không có nguy cơ làm hỏng desktop.
- **Vì sao loại:** hai bản sẽ lệch nhau, trái yêu cầu "giống hệt app".

### Option D: Một image, engine tự phục vụ file tĩnh (REJECTED)

- **Lý lẽ mạnh nhất:** một container, không cần proxy.
- **Vì sao loại:** yêu cầu có image cho cả frontend và backend; phải tự viết phần đăng nhập trong engine.

### Option E: nginx chung network namespace với engine để được coi là loopback (REJECTED)

- **Lý lẽ mạnh nhất:** gần như không phải sửa engine.
- **Vì sao loại:** mọi request web được tin như người dùng tại máy, gồm tắt engine và đọc file theo đường dẫn.

---

## 4. Compatibility, Migration & Rollback Strategy

- **Tương thích:** không đổi schema DB. Desktop không đặt server mode nên giữ hành vi cũ; thay đổi chung duy nhất là xử lý tín hiệu tắt.
- **Lệch với spec:** `api-contracts.md` yêu cầu sửa cả FastAPI khi đổi hợp đồng. Task này không thêm endpoint upload vào FastAPI vì desktop không gọi nó và image không chứa FastAPI.
- **Rủi ro chính:** đăng nhập qua HTTP để lộ mật khẩu trên mạng. Vì vậy mặc định chỉ mở `127.0.0.1`, tài liệu yêu cầu HTTPS khi mở ra ngoài.
- **Rollback:** đặt lại `VOICE_STUDIO_VERSION` về bản trước. Xoá phần web, Docker và workflow không ảnh hưởng desktop.
