# Implementation Plan: Bản web và Docker

**Status:** In Progress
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

- [ ] **Phase 4: Phát hành tự động**
  - [ ] `.github/workflows/docker.yml`
  - [ ] Thêm build web vào `ci.yml`
  - [ ] Phần chạy Docker trong `README.md`: đăng nhập, HTTPS cho mic, GPU, sao lưu volume, nâng cấp
  - *Kiểm chứng:* kiểm tra cú pháp workflow bằng `actionlint`

- [ ] **Phase 5: Rà soát**
  - [ ] Rà bảo mật: auth, CSRF, path traversal, secret trong log và môi trường worker
  - [ ] Cập nhật `.trellis/spec/` (architecture, api-contracts, security, desktop, build-test-release)
  - [ ] Đối chiếu từng Acceptance Criterion, ghi rõ mục nào chưa kiểm chứng được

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
