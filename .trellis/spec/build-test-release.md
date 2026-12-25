# Chạy, kiểm thử, phát hành

Yêu cầu: Node 24, Rust stable (edition 2024), `uv`, FFmpeg. Linux cần thêm gói Tauri/ALSA như trong `.github/workflows/ci.yml`; build native worker cần CMake và Clang.

## Chạy local

`npm run dev:desktop` mở Tauri và tự khởi động engine. Engine Rust chỉ được dùng khi **đã build**; repo mới clone sẽ rơi về FastAPI:

```bash
cargo build --manifest-path packages/studio-engine/Cargo.toml
cargo build --manifest-path packages/native-worker/Cargo.toml
npm run dev:desktop
```

`npm run dev:web` mở bản trình duyệt ở cổng 1421, proxy tới engine ở `VOICE_STUDIO_ENGINE_URL` (mặc định `127.0.0.1:6868`). Nó dùng `node_modules` của `apps/desktop`.

`npm run dev:engine` chạy bản FastAPI, không phải engine Rust. Desktop dùng lại engine nào đã trả lời `/health` ở cổng mặc định.

## Kiểm thử theo phần đã sửa

| Phần sửa | Lệnh |
|---|---|
| `packages/studio-engine` | `cargo test --manifest-path packages/studio-engine/Cargo.toml` |
| `packages/native-worker` | `cargo test --manifest-path packages/native-worker/Cargo.toml` |
| `packages/mcp-bridge` | `npm run check:mcp-bridge` |
| `apps/desktop/src`, `apps/web` | `npm run build:desktop`, `npm run build:web` |
| Dockerfile, nginx, compose | `docker compose build`, `docker compose up -d`, rồi thử đăng nhập, Bearer và `Origin` lạ qua cổng web |
| `apps/desktop/src-tauri` | `cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml` |
| `services/engine/app` | `npm run test:engine`, `npm run lint:engine` |
| `services/engine/drivers`, `adapter-sdk` | `scripts/verify_drivers.py` |

**CI không chạy test của `studio-engine` và `native-worker`.** Khi sửa hai package này phải chạy test ở máy và ghi kết quả vào PR.

## Phát hành

- Push tag `vX.Y.Z` chạy `release.yml`, tạo **draft** release: macOS arm64 và x64 (`.dmg`), Windows (NSIS), Linux (AppImage, deb). Bản build chưa ký.
- Cùng tag đó chạy `docker.yml`. Chỉ khi commit được tag đã nằm trong `dev` thì nó mới đẩy `ghcr.io/<chủ repo>/voice-studio-{engine,web}` (`linux/amd64` và `linux/arm64`, mỗi kiến trúc build trên runner riêng) với tag `X.Y.Z`, `X.Y`, `latest`; prerelease chỉ có tag phiên bản. Chạy tay thì chỉ build thử. Tag chỉ được gắn khi cả bốn bản build thành công. Image được đẩy ngay, không chờ release nháp được công bố.
- Image x64 build cho CPU có AVX2, image ARM64 cho mức nền ARMv8-A. Giữ các biến `GGML_*` trong `packages/studio-engine/Dockerfile`: mặc định whisper.cpp biên dịch theo CPU của runner và sẽ chết trên máy khác.
- `sea-g2p` không phát hành thư viện C cho Linux ARM64, nên Dockerfile của engine tự build từ commit đã ghim. Đổi `SEA_G2P_RELEASE_BASE` trong `runtime_downloader.rs` thì phải đổi commit này theo.
- Giữ `AWS_LC_SYS_NO_JITTER_ENTROPY=1` khi build engine trong Docker. Mặc định AWS-LC lấy ngẫu nhiên từ độ rung đồng hồ CPU và gọi `abort()` khi đồng hồ quá đều, làm engine chết không để lại log. Đã gặp trên ARM64 giả lập (2026-12-25).
- `docker-compose.yml` trỏ cố định tới `ghcr.io/baobinhday`; đổi chủ repo thì sửa file này.
- Build local: `npm run build:release`. `scripts/prepare-bundle.mjs` gom engine, 4 worker, MCP bridge, `uv`, `ffmpeg`, `ffprobe`, driver và SDK.
- Nâng phiên bản phải sửa đồng bộ `apps/desktop/package.json`, `src-tauri/Cargo.toml`, `tauri.conf.json`, `packages/studio-engine/Cargo.toml`, `packages/mcp-bridge/Cargo.toml`, `packages/native-worker/Cargo.toml`, `packages/vieneu-worker/Cargo.toml`, `services/engine/pyproject.toml`, `services/engine/app/main.py` và các lockfile.

Commit theo Conventional Commits bằng tiếng Anh.
