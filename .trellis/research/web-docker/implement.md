# Implementation Plan: Bản web và Docker

**Status:** Verification
**PRD Reference:** [prd.md](./prd.md)
**Design Reference:** [design.md](./design.md)

---

## 1. Ordered Implementation Checklist

- [x] **Phase 1: Engine sẵn sàng chạy server**
  - [x] Server mode trong `config.rs`, `main.rs`, `routes/settings.rs`, `routes/system.rs` (design 2.1)
  - [x] `POST /api/v1/dubbing/video` và `video_upload_id` trong `routes/production.rs`; dọn file quá hạn (design 2.2)
  - [x] `SIGTERM`, đóng SSE và hạn chờ khi tắt trong `main.rs`, `state.rs`, `routes/system.rs` (design 2.3)
  - [x] Test mới trong `packages/studio-engine/tests/`: server mode, quyền ngoài loopback, upload hợp lệ/sai đuôi/quá cỡ/path traversal
  - *Kiểm chứng:* `cargo test --manifest-path packages/studio-engine/Cargo.toml`; chạy engine, mở SSE, gửi `SIGTERM`

- [x] **Phase 2: Bản web**
  - [x] Tạo `apps/web` và script `dev:web`, `build:web` trong `package.json` gốc
  - [x] `DEFAULT_ENGINE_URL` theo cùng domain trong `lib/api.ts`
  - [x] Ẩn phần chỉ có ở desktop và phần mạng khi `server_mode` trong Settings, Integrations, Model Hub, Voices, STT, Dubbing
  - [x] Upload video có tiến độ, huỷ và lỗi trong `DubbingPage.tsx`
  - [x] Ghi mic rồi chép lời trong `SpeechToTextPage.tsx`, gồm trường hợp thiếu HTTPS
  - [x] Chuỗi mới ở 7 file locale; cập nhật `apiDocsData.ts`
  - *Kiểm chứng:* `npm run build:desktop`, `npm run build:web`; mở các trang ở 390px và 1280px, sáng và tối

- [x] **Phase 3: Docker**
  - [x] `.dockerignore`, `packages/studio-engine/Dockerfile` và entrypoint
  - [x] `apps/web/Dockerfile`, cấu hình nginx và entrypoint
  - [x] `docker-compose.yml`, `docker-compose.gpu.yml`, `.env.example`
  - *Kiểm chứng:* `docker compose config`, build cả hai image, chạy AC-1 đến AC-11

- [x] **Phase 4: Phát hành tự động**
  - [x] `.github/workflows/docker.yml`
  - [x] Thêm build web vào `ci.yml`
  - [x] Phần chạy Docker trong `README.md`: đăng nhập, HTTPS cho mic, GPU, sao lưu volume, nâng cấp
  - *Kiểm chứng:* kiểm tra cú pháp workflow bằng `actionlint`

- [x] **Phase 5: Rà soát**
  - [x] Rà bảo mật: auth, CSRF, path traversal, secret trong log và môi trường worker
  - [x] Cập nhật `.trellis/spec/` (architecture, api-contracts, security, desktop, build-test-release)
  - [x] Đối chiếu từng Acceptance Criterion, ghi rõ mục nào chưa kiểm chứng được

- [x] **Phase 6: Trang đăng nhập thay popup của trình duyệt**
  - [x] Phiên bằng cookie ký và giới hạn số lần thử trong `apps/web/nginx/`
  - [x] `SignInPage.tsx`, `lib/session.ts`, nút đăng xuất trong `AppShell.tsx`, chuỗi ở 7 file locale
  - *Kiểm chứng:* `npm run build:desktop`, build image web, chạy stack riêng rồi thử API và giao diện

---

## 2. Verification Commands

```bash
cargo test --manifest-path packages/studio-engine/Cargo.toml
npm run build:desktop
npm run build:web
docker compose config
docker compose build
```

---

## 3. Risk Watchlist

- Test `runtime_provisioner_downloads_and_verifies_ort_and_espeak` đã fail sẵn trên máy này; không tính là lỗi mới.
- Đã chạy thật trong image (2026-12-24): Kokoro ONNX, Whisper GGML, faster-whisper (driver Python), lồng tiếng ra MP4. Chưa chạy được model GGUF nào: worker trả lời `ping`, còn VieNeu cần codec phải xin quyền trên Hugging Face.
- Image build cho CPU có AVX2; Whisper và GGUF sẽ lỗi trên CPU không có AVX2 (một số NAS). README cần ghi rõ.
- Orpheus tự biên dịch `llama-cpp-python` ở lần cài đầu, mất khoảng 4 phút; vì vậy image có `g++` và `make`.
- Binary phải build và chạy trên cùng dòng Debian để tránh lệch glibc.
- Một số driver Python có thể cần thêm gói hệ thống; thử ít nhất một driver ONNX, một GGUF, một Whisper và một driver Python.
- `sysinfo` đọc RAM của host, nên đặt giới hạn RAM cho container có thể khiến engine chọn sai single/dual slot. Compose mẫu không đặt giới hạn.
- STT trên web vẫn đọc cả file vào RAM và giới hạn 512 MiB như hiện nay.
- Client có key gọi `/mcp` có thể yêu cầu engine đọc file âm thanh theo đường dẫn trong container (rủi ro đã ghi trong `spec-code-drift.md`).
- Package GHCR mới thường ở chế độ riêng tư; chủ repo cần tự đổi sang công khai nếu muốn người khác tải.
- `release.yml` chạy cùng tag và tạo release nháp; hai workflow độc lập nên một bên có thể lỗi riêng.
- AC-13 (đẩy image) chỉ kiểm chứng được khi người dùng push; AC-14 cần máy có GPU NVIDIA.
- Phiên bản action, base image và cú pháp nginx/Vite phải tra tài liệu mới nhất lúc viết.

---

## 4. Kết quả đối chiếu Acceptance Criteria (2026-12-25)

Chạy bằng `docker-compose.yml` trên Linux x86_64, không GPU, qua cổng web.

| AC | Kết quả | Bằng chứng |
| :--- | :--- | :--- |
| AC-1 | Đạt | Hai service `healthy`; trang trả 401 khi chưa đăng nhập, mở được sau khi đăng nhập |
| AC-2 | Đạt | Compose dừng và nêu tên biến thiếu; chạy image trực tiếp cũng dừng |
| AC-3 | Đạt | Cổng 6868 không mở trên host; 401 khi thiếu mật khẩu; 403 với `Origin` lạ, `null`, tiền tố, hậu tố, khác cổng |
| AC-4 | Đạt, mic giả lập | Cài Kokoro, tạo giọng, ghi mic và chép lời trên giao diện. Mic là luồng âm thanh thay thế, chưa thử micro thật |
| AC-5 | Đạt | Upload, xuất và phát MP4 trên giao diện; file sai định dạng bị báo lỗi; quá 2 GiB trả 413 |
| AC-6 | Đạt | Upload 1 GiB: RSS engine từ 16 lên 18 MB |
| AC-7 | Đạt | Tiến độ tải hiện trực tiếp; request 630 giây qua nginx trả 200 (upstream giả lập) |
| AC-8 | Đạt | `down` rồi `up`: còn giọng, lịch sử, model; venv faster-whisper không cài lại |
| AC-9 | Đạt | 0,8 giây khi trang đang mở, cả hai mã thoát 0 |
| AC-10 | Đạt | `PATCH` ba trường trả 400; xoá output và chẩn đoán trả 200 |
| AC-11 | Đạt | `/v1/audio/speech` và `/mcp` trả 200 với key, 401 khi thiếu |
| AC-12 | Đạt | Desktop build được (chưa mở app Tauri); engine 90 test đạt, 1 lỗi có từ trước |
| AC-13 | Đạt | Tag `v1.1.1` đẩy cả hai image lên GHCR (`1.1.1`, `1.1`, `latest`), tải công khai được. Đã chạy bản này: đăng nhập, chặn truy cập, mở các trang, tạo giọng |
| AC-14 | **Chưa kiểm chứng** | Cần máy có GPU NVIDIA. Mới kiểm tra bằng `docker compose config` |

**ARM64 (thêm ngày 2026-12-25).** Chạy bằng giả lập QEMU trên máy x64, chưa thử trên máy ARM thật:

- Web: 401 khi chưa đăng nhập, 200 sau khi đăng nhập, 403 với `Origin` lạ.
- Engine: ba worker trả lời `ping`; Whisper tiny chép đúng một đoạn tiếng Anh; `sea-g2p` tự build đọc được tiếng Việt; VieNeu v3 Turbo cài và tạo giọng được.
- Sửa lỗi engine tự sập ở kết nối HTTPS đầu tiên do AWS-LC: trước khi sửa 3/30 lần, sau khi sửa 0/30.
- Driver `dia` không cài được: `nari-tts` cần `triton==3.2.0`, chỉ có bản x64. Driver `dia2` cũng không cài được: `sphn` phải biên dịch bằng Rust, image không có. Các driver Linux khác có đủ gói theo `uv pip compile`, chưa cài thử từng cái.
- Tag `v1.1.2` đẩy cả hai image với `linux/amd64` và `linux/arm64` (runner ARM của GitHub build engine trong 6 phút). Đã khởi động lại image ARM64 tải từ GHCR: 15/15 lần không sập.

**Trang đăng nhập (thêm ngày 2026-12-25).** Chạy trên stack riêng với image web build từ nguồn:

- API: sai mật khẩu, body hỏng, cookie giả hoặc hết hạn, `Origin` lạ đều bị chặn; cookie không mở được `/v1` và `/mcp`; Bearer, SSE và upload 60 MB vẫn chạy.
- Khoá: lần thứ 7 liên tiếp trả 429, địa chỉ khác không bị ảnh hưởng, giả `X-Forwarded-For` vẫn gặp giới hạn tổng.
- Sau Traefik v3 với HTTPS: đăng nhập được, cookie có `Secure`.
- Giao diện: đủ các trạng thái ở 390px và 1280px, sáng và tối; đổi mật khẩu khi trang đang mở thì trang tự về đăng nhập.
- ARM64: chỉ kiểm tra image nginx có sẵn module njs, chưa chạy.
- Tag `v1.1.3` đẩy cả hai image cho x64 và ARM64. Đã chạy bản x64 tải từ GHCR: đăng nhập, chặn truy cập, Bearer và `Origin` lạ đều đúng.

Rà bảo mật: không thấy lỗi mới trong phần upload, key, nginx và workflow. Rủi ro còn lại nằm ở `.trellis/spec/security.md` (key có toàn quyền) và `.trellis/research/spec-code-drift.md` (MCP nhận đường dẫn). Lỗi cắt chuỗi theo byte làm sập engine đã được sửa sau đợt rà này.
