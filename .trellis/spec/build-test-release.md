# Chạy, kiểm thử, phát hành

Yêu cầu: Node 24, Rust stable (edition 2024), `uv`, FFmpeg. Linux cần thêm gói Tauri/ALSA như trong `.github/workflows/ci.yml`; build native worker cần CMake và Clang.

## Chạy local

`npm run dev:desktop` mở Tauri và tự khởi động engine. Engine Rust chỉ được dùng khi **đã build**; repo mới clone sẽ rơi về FastAPI:

```bash
cargo build --manifest-path packages/studio-engine/Cargo.toml
cargo build --manifest-path packages/native-worker/Cargo.toml
npm run dev:desktop
```

`npm run dev:engine` chạy bản FastAPI, không phải engine Rust. Desktop dùng lại engine nào đã trả lời `/health` ở cổng mặc định.

## Kiểm thử theo phần đã sửa

| Phần sửa | Lệnh |
|---|---|
| `packages/studio-engine` | `cargo test --manifest-path packages/studio-engine/Cargo.toml` |
| `packages/native-worker` | `cargo test --manifest-path packages/native-worker/Cargo.toml` |
| `packages/mcp-bridge` | `npm run check:mcp-bridge` |
| `apps/desktop/src` | `npm run build:desktop` |
| `apps/desktop/src-tauri` | `cargo test --manifest-path apps/desktop/src-tauri/Cargo.toml` |
| `services/engine/app` | `npm run test:engine`, `npm run lint:engine` |
| `services/engine/drivers`, `adapter-sdk` | `scripts/verify_drivers.py` |

**CI không chạy test của `studio-engine` và `native-worker`.** Khi sửa hai package này phải chạy test ở máy và ghi kết quả vào PR.

## Phát hành

- Push tag `vX.Y.Z` chạy `release.yml`, tạo **draft** release: macOS arm64 và x64 (`.dmg`), Windows (NSIS), Linux (AppImage, deb). Bản build chưa ký.
- Build local: `npm run build:release`. `scripts/prepare-bundle.mjs` gom engine, 3 worker, MCP bridge, `uv`, `ffmpeg`, `ffprobe`, driver và SDK.
- Nâng phiên bản phải sửa đồng bộ `apps/desktop/package.json`, `src-tauri/Cargo.toml`, `tauri.conf.json`, `packages/studio-engine/Cargo.toml`, `packages/mcp-bridge/Cargo.toml`, `packages/native-worker/Cargo.toml`, `services/engine/pyproject.toml`, `services/engine/app/main.py` và các lockfile.

Commit theo Conventional Commits bằng tiếng Anh.
